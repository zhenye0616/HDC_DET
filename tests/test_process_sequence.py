import numpy as np

import pipeline


class FakeMotion:
    def update(self, frame):
        return [(1, 2, 3, 4)]


class FakeTrack:
    def __init__(self):
        self.id = 1
        self.center = (10.2, 20.8)
        self.bbox = (8, 18, 4, 6)
        self.state = "tentative"
        self.evidence = 1
        self.hits = 2
        self.score_best = 0.6
        self.verdict_best = "MATCH_LOOSE"


def test_process_sequence_uses_first_frame_dims_two_update_order_and_callback(monkeypatch):
    created = {}
    calls = []

    class FakeTracker:
        def __init__(self, w, h):
            created["dims"] = (w, h)

        def update(self, detections, frame_idx):
            calls.append((frame_idx, [d.source_stage for d in detections]))
            return [FakeTrack()]

    monkeypatch.setattr(pipeline, "MotionProposer", lambda: FakeMotion())
    monkeypatch.setattr(pipeline, "TrackManager", FakeTracker)
    monkeypatch.setattr(
        pipeline,
        "sam_segments",
        lambda gen, bank, frame, generate_lock=None: [{
            "bbox": [5, 6, 7, 8],
            "area": 56,
            "score": 0.6,
            "verdict": "MATCH_LOOSE",
            "pose": [0, -90, 30],
            "polygon": [],
        }],
    )

    seen = []

    def on_frame(index, frame_rgb, motion_boxes, seg_records, tracks, history):
        seen.append((index, frame_rgb.shape, motion_boxes, seg_records, history[1]))

    frames = [
        (11, np.zeros((30, 50, 3), dtype=np.uint8)),
        (12, np.zeros((30, 50, 3), dtype=np.uint8)),
    ]
    pipeline.process_sequence(frames, object(), object(), on_frame=on_frame)

    assert created["dims"] == (50, 30)
    assert calls == [
        (0, ["motion"]),
        (0, ["sam"]),
        (1, ["motion"]),
        (1, ["sam"]),
    ]
    assert [s[0] for s in seen] == [11, 12]
    assert seen[-1][-1] == [[10, 20], [10, 20]]
