import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import detector_pipeline as dp


def test_iou_basic():
    assert dp._iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert dp._iou((0, 0, 10, 10), (100, 100, 5, 5)) == 0.0


def test_merge_dedupe_keeps_higher_score():
    a = {"bbox": [0, 0, 10, 10], "score": 0.9, "cls": "airplane"}
    b = {"bbox": [1, 1, 10, 10], "score": 0.4, "cls": "airplane"}   # overlaps a
    c = {"bbox": [80, 80, 10, 10], "score": 0.5, "cls": "bird"}     # separate
    out = dp._merge_dedupe([a, b, c])
    assert len(out) == 2
    assert out[0]["score"] == 0.9 and out[1]["bbox"][0] == 80


class _FakeDet:
    """Finds nothing full-frame; finds a box when handed a small crop."""
    def __init__(self):
        self.shapes = []

    def detect(self, arr):
        self.shapes.append(arr.shape[:2])
        if arr.shape[0] < 120:                 # a cropped ROI
            return [{"bbox": [2, 2, 8, 8], "score": 0.6, "cls": "airplane"}]
        return []


def test_motion_assist_rechecks_uncovered_roi():
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    det = _FakeDet()
    # no motion -> nothing found
    assert dp._motion_assisted_boxes(frame, det, None) == []
    # a motion ROI YOLO missed -> zoomed re-check finds the box, mapped back
    det2 = _FakeDet()
    boxes = dp._motion_assisted_boxes(frame, det2, [(300, 200, 40, 30)])
    assert len(boxes) == 1
    bx, by, bw, bh = boxes[0]["bbox"]
    assert 250 < bx < 360 and 160 < by < 250      # mapped near the ROI
    assert any(s[0] < 120 for s in det2.shapes)    # a crop was re-run
