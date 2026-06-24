"""Detector front-end temporal pipeline (v1, no training).

Hot path per frame:
  YOLO flying-object boxes (out-of-box COCO)
    -> brightness gate: keep dark/compact boxes, drop bright cloud FPs
       (validated separator: drones ~86-112, cloud junk ~139-184)
    -> existing TrackManager; YOLO+dark presence is the promotion evidence
       (a track confirms after 3 detections -> filters transient cloud flicker)
  The HDC bank runs on each kept box only to attach a TYPE/pose label -- it does
  NOT gate detection (its drone/cloud scores overlap, so gating kills recall).

Replaces SAM-everything + motion + discovery beats. Detection by YOLO,
identification by the bank.

v1 assumption: drones are darker than sky/cloud (true on this footage). If that
breaks, train YOLO on Det-Fly or add an HDC/contrast ROI stage before YOLO.
"""
from temporal import TrackManager, TemporalDetection, UNKNOWN_POSE
from detector import bank_type

BRIGHT_MAX = 125.0          # drop boxes brighter than this (cloud-like)


def _seg_record(bbox, bank_score, bank_verdict, pose, yolo_conf, bright):
    x, y, w, h = [int(v) for v in bbox]
    return {"bbox": [x, y, w, h], "area": int(w * h),
            "verdict": "MATCH_LOOSE",                 # a kept drone detection
            "score": round(float(yolo_conf), 4),      # detector confidence
            "pose": [round(float(p), 1) for p in pose],
            "bank_score": round(float(bank_score), 4),
            "bank_verdict": bank_verdict,
            "bright": round(float(bright), 1)}


def detect_and_match(frame_rgb, detector, bank, bright_max=BRIGHT_MAX):
    """YOLO -> brightness gate -> bank type label. Returns (segs, temporal_dets)."""
    g = frame_rgb.astype("float32").mean(axis=2)
    segs, dets = [], []
    for d in detector.detect(frame_rgb):
        x, y, w, h = [int(v) for v in d["bbox"]]
        crop = g[max(0, y):y + h, max(0, x):x + w]
        if crop.size == 0:
            continue
        bright = float(crop.mean())
        if bright > bright_max:
            continue                                  # cloud-like -> drop
        q = bank_type(frame_rgb, d["bbox"], bank)     # type label only
        if q is not None:
            bscore, bverdict, pose = q
        else:
            bscore, bverdict, pose = 0.0, "REJECT", (UNKNOWN_POSE,) * 3
        segs.append(_seg_record(d["bbox"], bscore, bverdict, pose, d["score"], bright))
        # YOLO+dark presence promotes (verdict forced so it counts as evidence);
        # the bank label rides along in pose/score for the inspector.
        dets.append(TemporalDetection((x, y, w, h), int(w * h), "sam",
                                      score=d["score"], verdict="MATCH_LOOSE",
                                      pose=tuple(pose)))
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
                              bright_max=BRIGHT_MAX):
    it = iter(_indexed(frames))
    try:
        first_index, first_frame = next(it)
    except StopIteration:
        raise ValueError("no frames to process")
    h, w = first_frame.shape[:2]
    tracker = TrackManager(w, h)
    history = {}

    def one(index, frame, ti):
        segs, dets = detect_and_match(frame, detector, bank, bright_max)
        tracks = tracker.update(dets, ti)
        _update_history(history, tracks)
        if on_frame is not None:
            on_frame(int(index), frame, [], segs, tracks, history)
        return tracks

    out = one(first_index, first_frame, 0)
    for ti, (index, frame) in enumerate(it, start=1):
        out = one(index, frame, ti)
    return out
