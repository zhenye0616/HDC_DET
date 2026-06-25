"""Detector front-end temporal pipeline (v1, no training).

Hot path per frame:
  [optional] motion ROI assist (frame-diff) -> re-run YOLO zoomed on moving
             regions YOLO missed, so small/faint drones get a clearer look
  YOLO flying-object boxes (out-of-box COCO)
    -> brightness gate: keep dark/compact boxes, drop bright cloud FPs
       (validated separator: drones ~86-112, cloud junk ~139-184)
    -> existing TrackManager; YOLO+dark presence is the promotion evidence
       (a track confirms after 3 detections -> filters transient cloud flicker)
  The HDC bank runs on each kept box only to attach a TYPE/pose label.

Detection by YOLO, identification by the bank. The motion assist is the
"signal-processing before YOLO" stage -- opt-in, since cropping + re-running
YOLO per ROI costs latency.
"""
from temporal import TrackManager, TemporalDetection, UNKNOWN_POSE
from detector import bank_type
from motion import MotionProposer

BRIGHT_MAX = 125.0          # drop boxes brighter than this (cloud-like)
MOTION_ROI_CAP = 6          # max motion ROIs to re-check per frame (latency cap)
ROI_PAD = 0.6               # pad a motion ROI by this fraction before re-running
DUP_IOU = 0.5               # an ROI re-check box this close to an existing one is
                            # the same drone -> not added (so we never duplicate)


def _iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0, x1 - x0), max(0, y1 - y0)
    inter = iw * ih
    if inter == 0:
        return 0.0
    return inter / (aw * ah + bw * bh - inter)


def _detect_in_roi(detector, frame_rgb, box):
    """Crop a padded motion ROI and re-run YOLO on it. The small crop is
    letterboxed up to the detector's imgsz, so a tiny drone becomes large and
    detectable. Detections are mapped back to full-frame coords."""
    H, W = frame_rgb.shape[:2]
    x, y, w, h = [int(v) for v in box]
    px, py = int(w * ROI_PAD), int(h * ROI_PAD)
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(W, x + w + px), min(H, y + h + py)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []
    crop = frame_rgb[y0:y1, x0:x1]
    out = []
    for d in detector.detect(crop):
        bx, by, bw, bh = d["bbox"]
        out.append({"bbox": [x0 + bx, y0 + by, bw, bh],
                    "score": d["score"], "cls": d["cls"]})
    return out


def _motion_assisted_boxes(frame_rgb, detector, motion_boxes, dup_iou=DUP_IOU):
    """Full-frame YOLO (NMS-clean) + zoomed re-check of the largest UNCOVERED
    motion ROIs. Full-frame detections are AUTHORITATIVE and never dropped --
    YOLO's own NMS already separated distinct drones. ROI re-check boxes are
    only ADDED when they don't duplicate an existing detection, so distinct
    drones are never merged."""
    dets = detector.detect(frame_rgb)
    if motion_boxes:
        uncovered = [mb for mb in motion_boxes
                     if not any(_iou(mb, d["bbox"]) > 0.1 for d in dets)]
        uncovered.sort(key=lambda b: -(b[2] * b[3]))      # largest first
        for mb in uncovered[:MOTION_ROI_CAP]:
            for rb in _detect_in_roi(detector, frame_rgb, mb):
                if not any(_iou(rb["bbox"], d["bbox"]) > dup_iou for d in dets):
                    dets.append(rb)                        # add only if novel
    return dets


def _seg_record(bbox, bank_score, bank_verdict, pose, yolo_conf, bright):
    x, y, w, h = [int(v) for v in bbox]
    return {"bbox": [x, y, w, h], "area": int(w * h),
            "verdict": "MATCH_LOOSE",
            "score": round(float(yolo_conf), 4),
            "pose": [round(float(p), 1) for p in pose],
            "bank_score": round(float(bank_score), 4),
            "bank_verdict": bank_verdict,
            "bright": round(float(bright), 1)}


def detect_and_match(frame_rgb, detector, bank, bright_max=BRIGHT_MAX,
                     motion_boxes=None):
    """YOLO (+motion assist) -> brightness gate -> bank type label."""
    g = frame_rgb.astype("float32").mean(axis=2)
    raw = _motion_assisted_boxes(frame_rgb, detector, motion_boxes)
    segs, dets = [], []
    for d in raw:
        x, y, w, h = [int(v) for v in d["bbox"]]
        crop = g[max(0, y):y + h, max(0, x):x + w]
        if crop.size == 0:
            continue
        bright = float(crop.mean())
        if bright > bright_max:
            continue
        q = bank_type(frame_rgb, d["bbox"], bank)
        if q is not None:
            bscore, bverdict, pose = q
        else:
            bscore, bverdict, pose = 0.0, "REJECT", (UNKNOWN_POSE,) * 3
        segs.append(_seg_record(d["bbox"], bscore, bverdict, pose, d["score"], bright))
        dets.append(TemporalDetection((x, y, w, h), int(w * h), "sam",
                                      score=d["score"], verdict="MATCH_LOOSE",
                                      pose=tuple(pose), bank_score=float(bscore),
                                      bank_verdict=bverdict))
    return segs, dets


def _indexed(frames):
    for i, item in enumerate(frames):
        if isinstance(item, tuple) and len(item) == 2:
            yield item
        else:
            yield i, item


def _update_history(history, tracks):
    for t in tracks:
        history.setdefault(t.id, []).append([int(t.center[0]), int(t.center[1])])
        history[t.id] = history[t.id][-30:]


def process_sequence_detector(frames, detector, bank, on_frame=None,
                              bright_max=BRIGHT_MAX, motion_assist=False):
    it = iter(_indexed(frames))
    try:
        first_index, first_frame = next(it)
    except StopIteration:
        raise ValueError("no frames to process")
    h, w = first_frame.shape[:2]
    tracker = TrackManager(w, h)
    motion = MotionProposer() if motion_assist else None
    history = {}

    def one(index, frame, ti):
        mboxes = motion.update(frame) if motion is not None else None
        segs, dets = detect_and_match(frame, detector, bank, bright_max, mboxes)
        tracks = tracker.update(dets, ti)
        _update_history(history, tracks)
        if on_frame is not None:
            on_frame(int(index), frame, [], segs, tracks, history)
        return tracks

    out = one(first_index, first_frame, 0)
    for ti, (index, frame) in enumerate(it, start=1):
        out = one(index, frame, ti)
    return out
