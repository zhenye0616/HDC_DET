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
        lambda gen, bank, frame, generate_lock=None, **kwargs: [{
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


def test_discovery_beats_runs_sam_every_n_frames(monkeypatch):
    # With sam_every=3, expensive SAM runs only on beat frames (0, 3),
    # while cheap motion runs every frame and the tracker coasts between.
    calls = []
    sam_count = {"n": 0}
    tracker_kwargs = {}

    class FakeTracker:
        def __init__(self, w, h, **kwargs):
            tracker_kwargs.update(kwargs)

        def update(self, detections, frame_idx):
            stage = detections[0].source_stage if detections else "none"
            calls.append((frame_idx, stage))
            return [FakeTrack()]

    def fake_sam(gen, bank, frame, generate_lock=None, **kwargs):
        sam_count["n"] += 1
        return [{"bbox": [5, 6, 7, 8], "area": 56, "score": 0.6,
                 "verdict": "MATCH_LOOSE", "pose": [0, -90, 30], "polygon": []}]

    monkeypatch.setattr(pipeline, "MotionProposer", lambda: FakeMotion())
    monkeypatch.setattr(pipeline, "TrackManager", FakeTracker)
    monkeypatch.setattr(pipeline, "sam_segments", fake_sam)

    seen = []
    frames = [(i, np.zeros((30, 50, 3), dtype=np.uint8)) for i in range(5)]
    pipeline.process_sequence(
        frames, object(), object(),
        on_frame=lambda *a: seen.append(a[0]), sam_every=3)

    motion_frames = [fi for fi, stage in calls if stage == "motion"]
    sam_frames = [fi for fi, stage in calls if stage == "sam"]
    assert motion_frames == [0, 1, 2, 3, 4]   # cheap motion every frame
    assert sam_frames == [0, 3]               # SAM only on beats
    assert sam_count["n"] == 2
    assert seen == [0, 1, 2, 3, 4]            # every frame still rendered
    # Between beats the tracker coasts, so both the miss horizon and the
    # display-freshness window must scale with the beat interval.
    assert tracker_kwargs["max_misses"] == 6
    assert tracker_kwargs["display_max_sam_age"] == 3


def test_process_sequence_passes_point_matches_to_new_callback(monkeypatch):
    class FakeTracker:
        def __init__(self, w, h):
            pass

        def update(self, detections, frame_idx):
            return [FakeTrack()]

    def fake_sam(gen, bank, frame, generate_lock=None, **kwargs):
        return ([{
            "bbox": [5, 6, 7, 8],
            "area": 56,
            "score": 0.6,
            "verdict": "MATCH_LOOSE",
            "pose": [0, -90, 30],
            "polygon": [],
        }], [{"rescued": True, "point_score": 0.7}])

    monkeypatch.setattr(pipeline, "MotionProposer", lambda: FakeMotion())
    monkeypatch.setattr(pipeline, "TrackManager", FakeTracker)
    monkeypatch.setattr(pipeline, "sam_segments", fake_sam)

    seen = []

    def on_frame(index, frame_rgb, motion_boxes, seg_records, tracks, history,
                 point_matches):
        seen.append(point_matches)

    frames = [(31, np.zeros((30, 50, 3), dtype=np.uint8))]
    pipeline.process_sequence(frames, object(), object(), on_frame=on_frame)

    assert seen == [[{"rescued": True, "point_score": 0.7}]]


def test_motion_guided_backend_passes_motion_rois_to_segmenter(monkeypatch):
    calls = []

    class FakePromptSegmenter:
        def generate_from_rois(self, frame, rois):
            calls.append((frame.shape, list(rois)))
            mask = np.zeros(frame.shape[:2], dtype=bool)
            mask[2:10, 1:9] = True
            return [{"segmentation": mask, "bbox": [1, 2, 8, 8], "area": 64}]

    class FakeBank:
        def query(self, mask):
            return 0.72, "MATCH_STRICT", (0, -90, 30)

    class FakeTracker:
        def __init__(self, w, h):
            pass

        def update(self, detections, frame_idx):
            return [FakeTrack()]

    monkeypatch.setattr(pipeline, "TrackManager", FakeTracker)

    seen = []
    frames = [(21, np.zeros((20, 30, 3), dtype=np.uint8))]
    pipeline.process_sequence(
        frames, FakePromptSegmenter(), FakeBank(),
        motion=FakeMotion(),
        on_frame=lambda *a: seen.append(a),
    )

    assert calls == [((20, 30, 3), [(1, 2, 3, 4)])]
    seg = seen[0][3][0]
    assert seg["backend"] == "sam2"
    assert seg["bbox"] == [1, 2, 8, 8]


def test_sam2_segments_keep_best_overlapping_hdc_candidate():
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    high = np.zeros(frame.shape[:2], dtype=bool)
    high[4:16, 4:16] = True
    low = np.zeros(frame.shape[:2], dtype=bool)
    low[4:16, 4:16] = True
    far = np.zeros(frame.shape[:2], dtype=bool)
    far[22:34, 22:34] = True

    class FakePromptSegmenter:
        def generate_from_rois(self, frame, rois):
            return [
                {"segmentation": low, "bbox": [4, 4, 12, 12], "area": 144},
                {"segmentation": high, "bbox": [4, 4, 12, 12], "area": 144},
                {"segmentation": far, "bbox": [22, 22, 12, 12], "area": 144},
            ]

    class FakeBank:
        def query(self, mask):
            if mask is high:
                return 0.78, "MATCH_STRICT", (0, -90, 30)
            if mask is low:
                return 0.62, "MATCH_LOOSE", (0, -90, 30)
            return 0.65, "MATCH_LOOSE", (45, -60, 0)

    segs = pipeline.sam_segments(
        FakePromptSegmenter(), FakeBank(), frame,
        rois=[(0, 0, 20, 20)])

    assert len(segs) == 2
    assert segs[0]["score"] == 0.78
    assert segs[0]["bbox"] == [4, 4, 12, 12]
    assert segs[1]["bbox"] == [22, 22, 12, 12]
