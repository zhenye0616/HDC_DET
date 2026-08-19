"""Shared temporal processing loop for CLI and server video jobs."""
import inspect

from evalcore import MIN_AREA, MAX_FRAC
from motion import MotionProposer
from point_match import (POINT_MATCH_ACCEPT_SCORE, POINT_MATCH_DEBUG_SCORE,
                         POINT_MATCH_MIN_HDC, POINT_MATCH_TOPK)
from temporal import TrackManager, TemporalDetection
from trackio import _mask_polygon


def _bbox_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0, x1 - x0), max(0, y1 - y0)
    inter = iw * ih
    den = aw * ah + bw * bh - inter
    return inter / den if den > 0 else 0.0


def _suppress_overlapping(records, iou_thresh=0.70):
    kept = []
    def rank(x):
        score = x.get("score", x.get("point_score", x.get("hdc_score", 0.0)))
        return -float(score), int(x.get("area", 0))

    for r in sorted(records, key=rank):
        if all(_bbox_iou(tuple(r["bbox"]), tuple(k["bbox"])) < iou_thresh
               for k in kept):
            kept.append(r)
    return kept


def _topk_candidates(bank, mask, k=POINT_MATCH_TOPK):
    if hasattr(bank, "topk"):
        return bank.topk(mask, k=k)
    q = bank.query(mask)
    if q is None:
        return []
    score, verdict, pose = q
    return [{
        "score": float(score),
        "verdict": verdict,
        "pose": tuple(pose),
        "index": 0,
    }]


def _rounded_pose(pose):
    return [round(float(p), 1) for p in pose]


def _callback_accepts_point_matches(on_frame):
    try:
        params = inspect.signature(on_frame).parameters.values()
    except (TypeError, ValueError):
        return False
    positional = 0
    for p in params:
        if p.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                      inspect.Parameter.POSITIONAL_OR_KEYWORD):
            positional += 1
    return positional >= 7


def _generate(gen, frame, generate_lock=None, rois=None):
    def call():
        if not rois:
            return []
        if not hasattr(gen, "generate_from_rois"):
            raise TypeError("motion-guided SAM2 segmenter must implement generate_from_rois")
        return gen.generate_from_rois(frame, rois)

    if generate_lock is None:
        return call()
    with generate_lock:
        return call()


def sam_segments(gen, bank, frame, generate_lock=None, rois=None,
                 point_matcher=None, return_debug=False):
    """Run motion-prompted SAM2 and query the bank with localized silhouettes."""
    masks = _generate(gen, frame, generate_lock=generate_lock, rois=rois)
    fa = frame.shape[0] * frame.shape[1]
    kept = [m for m in masks
            if MIN_AREA <= int(m["area"]) <= MAX_FRAC * fa]
    # Shape matching prefers the super-resolved crop-space silhouette when the
    # zoom path provides one; all spatial fields stay frame-space.
    silhouettes = [m.get("segmentation_hires", m["segmentation"])
                   for m in kept]
    if hasattr(bank, "topk_batch"):
        tops = bank.topk_batch(silhouettes, k=POINT_MATCH_TOPK)
    else:
        tops = [_topk_candidates(bank, s, k=POINT_MATCH_TOPK)
                for s in silhouettes]
    records = []
    point_records = []
    for m, top in zip(kept, tops):
        area = int(m["area"])
        if not top:
            continue
        best = top[0]
        score = float(best["score"])
        verdict = best["verdict"]
        pose = tuple(best["pose"])
        point = None
        if point_matcher is not None and score >= POINT_MATCH_MIN_HDC:
            point = point_matcher.match(
                m.get("segmentation_hires", m["segmentation"]), top)

        point_rescue = (
            verdict == "REJECT" and
            point is not None and
            point["point_score"] >= POINT_MATCH_ACCEPT_SCORE
        )
        if point is not None and point["point_score"] >= POINT_MATCH_DEBUG_SCORE:
            point_records.append({
                "bbox": [int(v) for v in m["bbox"]],
                "area": area,
                "_mask": m["segmentation"],
                "hdc_score": round(float(score), 4),
                "hdc_verdict": verdict,
                "point_score": point["point_score"],
                "point_distance": point["point_distance"],
                "pose": point["pose"],
                "bank_index": point["bank_index"],
                "accepted": verdict != "REJECT" or point_rescue,
                "rescued": point_rescue,
            })
        if verdict == "REJECT" and not point_rescue:
            continue
        if point_rescue:
            verdict = "MATCH_POINT"
            pose = tuple(point["pose"])
        x, y, w, h = [int(v) for v in m["bbox"]]
        match_source = "hdc" if best["verdict"] != "REJECT" else "point_match"
        records.append({
            "bbox": [x, y, w, h],
            "area": area,
            "score": round(float(score), 4),
            "verdict": verdict,
            "hdc_verdict": best["verdict"],
            "pose": _rounded_pose(pose),
            "_mask": m["segmentation"],
            "backend": "sam2",
            "match_source": match_source,
            "point_score": None if point is None else point["point_score"],
            "point_distance": None if point is None else point["point_distance"],
        })
    records = _suppress_overlapping(records)
    records.sort(key=lambda r: -r["score"])
    point_records = _suppress_overlapping(point_records)
    point_records = sorted(
        point_records,
        key=lambda r: (r.get("rescued", False), r.get("accepted", False),
                       r.get("point_score", 0.0), r.get("hdc_score", 0.0)),
        reverse=True,
    )[:24]
    # Boundary polygons are only needed for records that survive suppression,
    # so extract contours after filtering instead of per candidate.
    for r in records:
        r["polygon"] = _mask_polygon(r.pop("_mask"))
    for r in point_records:
        r["polygon"] = _mask_polygon(r.pop("_mask"))
    return (records, point_records) if return_debug else records


def detections_from_segments(seg_records):
    return [
        TemporalDetection(tuple(r["bbox"]), r["area"], "sam",
                          score=r["score"], verdict=r["verdict"],
                          pose=tuple(r["pose"]),
                          bank_score=r["score"],
                          bank_verdict=r.get("hdc_verdict", r["verdict"]))
        for r in seg_records
    ]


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


def process_sequence(frames, gen, bank, on_frame=None, generate_lock=None,
                     sam_every=1, motion=None, point_matcher=None):
    # Discovery beats: segmentation runs only every `sam_every` frames; cheap
    # motion runs every frame and the tracker coasts between beats. Motion boxes
    # are the only prompts SAM2 receives; the segmenter never scans full frames.
    iterator = iter(_indexed(frames))
    try:
        first_index, first_frame = next(iterator)
    except StopIteration:
        raise ValueError("no frames to process")

    h, w = first_frame.shape[:2]
    sam_every = max(1, int(sam_every or 1))
    motion = motion or MotionProposer()
    tm_kwargs = {} if sam_every <= 1 else {
        "max_misses": max(5, 2 * sam_every),
        "display_max_sam_age": max(2, sam_every),
    }
    tracker = TrackManager(w, h, **tm_kwargs)
    history = {}
    pass_point_matches = (
        on_frame is not None and _callback_accepts_point_matches(on_frame)
    )

    def process_one(index, frame, tracker_index):
        motion_boxes = motion.update(frame)
        tracks = tracker.update(
            [TemporalDetection(tuple(b), int(b[2] * b[3]), "motion")
             for b in motion_boxes],
            tracker_index,
        )
        if tracker_index % sam_every == 0:               # beat frame
            sam_result = sam_segments(
                gen, bank, frame,
                generate_lock=generate_lock,
                rois=motion_boxes,
                point_matcher=point_matcher,
                return_debug=True,
            )
            if isinstance(sam_result, tuple) and len(sam_result) == 2:
                seg_records, point_matches = sam_result
            else:
                seg_records, point_matches = sam_result, []
            tracks = tracker.update(detections_from_segments(seg_records),
                                    tracker_index)
        else:                                            # coast on motion only
            seg_records = []
            point_matches = []
        _update_history(history, tracks)
        if on_frame is not None:
            if pass_point_matches:
                on_frame(int(index), frame, motion_boxes, seg_records, tracks,
                         history, point_matches)
            else:
                on_frame(int(index), frame, motion_boxes, seg_records, tracks,
                         history)
        return tracks

    final_tracks = process_one(first_index, first_frame, 0)
    for tracker_index, (index, frame) in enumerate(iterator, start=1):
        final_tracks = process_one(index, frame, tracker_index)
    return final_tracks
