import numpy as np

from hdc_det.mask_geometry import mask_polygon
from hdc_det.trackio import serialize_frame


def test_mask_polygon_returns_boundary_points():
    mask = np.zeros((10, 12), dtype=bool)
    mask[2:8, 3:9] = True
    poly = mask_polygon(mask)
    assert poly
    assert all(len(p) == 2 for p in poly)


def test_serialize_frame_matched_record_yields_one_segment():
    record = {
        "index": 4,
        "bbox": [2, 3, 4, 5],
        "area": 20,
        "score": 0.7,
        "verdict": "MATCH_LOOSE",
        "pose": [0, -90, 30],
        "polygon": [[2, 3], [6, 3]],
        "match_polygon": [[0, 0], [4, 0], [2, 5]],
        "match_source": "otsu_refined",
    }
    row = serialize_frame(record)
    assert row == {
        "index": 4,
        "segments": [{
            "bbox": [2, 3, 4, 5],
            "score": 0.7,
            "verdict": "MATCH_LOOSE",
            "pose": [0, -90, 30],
            "polygon": [[2, 3], [6, 3]],
            "match_polygon": [[0, 0], [4, 0], [2, 5]],
            "match_source": "otsu_refined",
        }],
    }
    assert "explain" not in row["segments"][0]
    assert "mask" not in row["segments"][0]


def test_serialize_frame_no_mask_record_yields_empty_segments():
    row = serialize_frame({"index": 7, "bbox": None, "area": 0})
    assert row == {"index": 7, "segments": []}


def test_serialize_frame_includes_optional_memory_index():
    row = serialize_frame({
        "index": 4,
        "bbox": [2, 3, 4, 5],
        "score": 0.7,
        "verdict": "MATCH_LOOSE",
        "pose": [0, -90, 30],
        "memory_index": np.int64(17),
    })

    assert row["segments"][0]["memory_index"] == 17
