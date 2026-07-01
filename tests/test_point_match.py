import numpy as np

import pipeline
from point_match import PointMatcher, mask_points, point_score, symmetric_chamfer


def _square_mask():
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:24, 9:23] = True
    return mask


def test_mask_points_normalizes_and_matches_itself():
    pts = mask_points(_square_mask())

    assert pts is not None
    assert abs(float(pts.mean())) < 1e-6
    assert symmetric_chamfer(pts, pts) == 0.0
    assert point_score(0.0) == 1.0


def test_point_matcher_scores_hdc_candidate_geometry():
    mask = _square_mask()
    pts = mask_points(mask)
    matcher = PointMatcher([pts])

    out = matcher.match(mask, [{
        "index": 0,
        "score": 0.5,
        "verdict": "REJECT",
        "pose": (0, -90, 0),
    }])

    assert out["bank_index"] == 0
    assert out["point_score"] >= 0.99
    assert out["pose"] == [0.0, -90.0, 0.0]


def test_sam_segments_rescues_hdc_reject_with_point_match():
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    mask = np.zeros(frame.shape[:2], dtype=bool)
    mask[10:22, 11:23] = True

    class FakePromptSegmenter:
        def generate_from_rois(self, frame, rois):
            return [{"segmentation": mask, "bbox": [11, 10, 12, 12], "area": 144}]

    class FakeBank:
        def topk(self, mask, k=12):
            return [{
                "score": 0.5,
                "verdict": "REJECT",
                "pose": (45, 30, 0),
                "index": 7,
            }]

    class FakePointMatcher:
        def match(self, mask, candidates):
            return {
                "point_score": 0.8,
                "point_distance": 0.07,
                "bank_index": 7,
                "pose": [45.0, 30.0, 0.0],
            }

    segs, point_matches = pipeline.sam_segments(
        FakePromptSegmenter(), FakeBank(), frame,
        rois=[(8, 8, 20, 20)],
        point_matcher=FakePointMatcher(),
        return_debug=True,
    )

    assert len(segs) == 1
    assert segs[0]["verdict"] == "MATCH_POINT"
    assert segs[0]["hdc_verdict"] == "REJECT"
    assert segs[0]["match_source"] == "point_match"
    assert segs[0]["point_score"] == 0.8
    assert point_matches[0]["rescued"] is True
