import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from evalcore import bbox_iou, assign_segment, score_segments, MIN_AREA


def test_bbox_iou_basic():
    assert bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert bbox_iou((0, 0, 10, 10), (100, 100, 5, 5)) == 0.0


def test_assign_prefers_higher_iou_region():
    regions = [{"bbox": (0, 0, 10, 10), "label": "distractor"},
               {"bbox": (0, 0, 20, 20), "label": "target"}]
    # segment (0,0,18,18): higher IoU with the 20x20 target than the 10x10
    assert assign_segment((0, 0, 18, 18), regions) == ("target", 1)


def test_assign_containment_when_low_iou():
    # tiny segment fully inside a large region: low IoU but >=80% contained
    regions = [{"bbox": (0, 0, 100, 100), "label": "target"}]
    assert assign_segment((10, 10, 4, 4), regions) == ("target", 0)


def test_assign_background_when_no_region():
    regions = [{"bbox": (0, 0, 10, 10), "label": "target"}]
    assert assign_segment((500, 500, 5, 5), regions) == ("background", None)


def test_score_segments_filters_area_and_skips_none():
    regions = [{"bbox": (0, 0, 50, 50), "label": "target"}]
    segments = [
        {"mask": "big_target", "bbox": (0, 0, 40, 40), "area": 1600},
        {"mask": "too_small", "bbox": (0, 0, 3, 3), "area": MIN_AREA - 1},
        {"mask": "degenerate", "bbox": (0, 0, 30, 30), "area": 900},
        {"mask": "far_bg", "bbox": (900, 900, 20, 20), "area": 400},
    ]
    scores = {"big_target": 0.91, "degenerate": None, "far_bg": 0.10}
    out = score_segments(segments, regions, lambda m: scores[m],
                         frame_area=1000 * 1000)
    # too_small dropped by area gate; degenerate dropped by None score
    assert [o["bbox"] for o in out] == [(0, 0, 40, 40), (900, 900, 20, 20)]
    assert out[0] == {"bbox": (0, 0, 40, 40), "score": 0.91,
                      "assigned": "target", "region_idx": 0}
    assert out[1]["assigned"] == "background" and out[1]["region_idx"] is None
