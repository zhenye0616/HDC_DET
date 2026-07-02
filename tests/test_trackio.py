import numpy as np

from trackio import _mask_polygon, serialize_frame


class T:
    id = 7
    state = "confirmed"
    bbox = (1, 2, 3, 4)
    evidence = 3
    hits = 5
    score_best = 0.81234
    verdict_best = "MATCH_STRICT"
    pose_best = (180, -75, 0)


def test_mask_polygon_returns_boundary_points():
    mask = np.zeros((10, 12), dtype=bool)
    mask[2:8, 3:9] = True
    poly = _mask_polygon(mask)
    assert poly
    assert all(len(p) == 2 for p in poly)


def test_serialize_frame_canonical_shape_omits_explain_and_mask():
    seg = {
        "bbox": [2, 3, 4, 5],
        "area": 20,
        "score": 0.7,
        "verdict": "MATCH_LOOSE",
        "pose": [0, -90, 30],
        "polygon": [[2, 3], [6, 3]],
    }
    row = serialize_frame(4, [(1, 1, 2, 2)], [seg], [T()], {7: [[2, 4]]})
    assert row == {
        "index": 4,
        "motion": [[1, 1, 2, 2]],
        "segments": [seg],
        "tracks": [{
            "id": 7,
            "state": "confirmed",
            "bbox": [1, 2, 3, 4],
            "evidence": 3,
            "hits": 5,
            "score_best": 0.8123,
            "verdict_best": "MATCH_STRICT",
            "pose": [180.0, -75.0, 0.0],
            "pos_fresh": True,
            "path": [[2, 4]],
        }],
        "confirmed": 1,
    }
    assert "explain" not in row["segments"][0]
    assert "mask" not in row["segments"][0]


def test_serialize_frame_carries_stale_position_flag():
    class Stale(T):
        pos_fresh = False

    row = serialize_frame(0, [], [], [Stale()], {})
    assert row["tracks"][0]["pos_fresh"] is False
