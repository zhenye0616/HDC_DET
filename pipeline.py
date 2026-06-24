"""Shared temporal processing loop for CLI and server video jobs."""
from evalcore import MIN_AREA, MAX_FRAC
from motion import MotionProposer
from temporal import TrackManager, TemporalDetection
from trackio import _mask_polygon


def _generate(gen, frame, generate_lock=None):
    if generate_lock is None:
        return gen.generate(frame)
    with generate_lock:
        return gen.generate(frame)


def sam_segments(gen, bank, frame, generate_lock=None):
    """Run full-frame SAM and query the bank with SAM silhouettes only."""
    masks = _generate(gen, frame, generate_lock=generate_lock)
    fa = frame.shape[0] * frame.shape[1]
    records = []
    for m in masks:
        area = int(m["area"])
        if area < MIN_AREA or area > MAX_FRAC * fa:
            continue
        q = bank.query(m["segmentation"])
        if q is None:
            continue
        score, verdict, pose = q
        x, y, w, h = [int(v) for v in m["bbox"]]
        records.append({
            "bbox": [x, y, w, h],
            "area": area,
            "score": round(float(score), 4),
            "verdict": verdict,
            "pose": [round(float(p), 1) for p in pose],
            "polygon": _mask_polygon(m["segmentation"]),
        })
    records.sort(key=lambda r: -r["score"])
    return records


def detections_from_segments(seg_records):
    return [
        TemporalDetection(tuple(r["bbox"]), r["area"], "sam",
                          score=r["score"], verdict=r["verdict"],
                          pose=tuple(r["pose"]))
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
                     sam_every=1):
    # Discovery beats: full-frame SAM runs only every `sam_every` frames; cheap
    # motion runs every frame and the tracker coasts between beats. SAM stays
    # the sole bank authority (LD-1) and full-frame on its cadence (LD-2) -- we
    # change only WHEN it runs, never WHAT it segments. max_misses must outlast
    # one inter-beat gap so a confirmed track survives between beats even if
    # motion drops it.
    iterator = iter(_indexed(frames))
    try:
        first_index, first_frame = next(iterator)
    except StopIteration:
        raise ValueError("no frames to process")

    h, w = first_frame.shape[:2]
    motion = MotionProposer()
    tm_kwargs = {} if sam_every <= 1 else {"max_misses": max(5, 2 * sam_every)}
    tracker = TrackManager(w, h, **tm_kwargs)
    history = {}
    final_tracks = []

    def process_one(index, frame, tracker_index):
        motion_boxes = motion.update(frame)
        tracks = tracker.update(
            [TemporalDetection(tuple(b), int(b[2] * b[3]), "motion")
             for b in motion_boxes],
            tracker_index,
        )
        if tracker_index % sam_every == 0:               # beat frame
            seg_records = sam_segments(gen, bank, frame,
                                       generate_lock=generate_lock)
            tracks = tracker.update(detections_from_segments(seg_records),
                                    tracker_index)
        else:                                            # coast on motion only
            seg_records = []
        _update_history(history, tracks)
        if on_frame is not None:
            on_frame(int(index), frame, motion_boxes, seg_records, tracks, history)
        return tracks

    final_tracks = process_one(first_index, first_frame, 0)
    for tracker_index, (index, frame) in enumerate(iterator, start=1):
        final_tracks = process_one(index, frame, tracker_index)
    return final_tracks
