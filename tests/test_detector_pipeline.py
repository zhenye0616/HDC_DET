import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import detector_pipeline as dp


def test_iou_basic():
    assert dp._iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert dp._iou((0, 0, 10, 10), (100, 100, 5, 5)) == 0.0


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
    assert dp._motion_assisted_boxes(frame, det, None) == []
    det2 = _FakeDet()
    boxes = dp._motion_assisted_boxes(frame, det2, [(300, 200, 40, 30)])
    assert len(boxes) == 1
    bx, by, bw, bh = boxes[0]["bbox"]
    assert 250 < bx < 360 and 160 < by < 250
    assert any(s[0] < 120 for s in det2.shapes)


class _TwoBoxDet:
    """Two OVERLAPPING-but-distinct full-frame boxes (IoU~0.53, both kept by
    YOLO NMS); a crop returns a far-away novel box."""
    A = {"bbox": [100, 100, 30, 30], "score": 0.9, "cls": "airplane"}
    B = {"bbox": [105, 105, 30, 30], "score": 0.85, "cls": "airplane"}

    def detect(self, arr):
        if arr.shape[0] < 120:
            return [{"bbox": [2, 2, 10, 10], "score": 0.6, "cls": "bird"}]
        return [dict(self.A), dict(self.B)]


def test_motion_never_merges_distinct_fullframe_boxes():
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    # sanity: the two full-frame boxes overlap above the old 0.4 dedupe threshold
    assert dp._iou(_TwoBoxDet.A["bbox"], _TwoBoxDet.B["bbox"]) > 0.4
    out = dp._motion_assisted_boxes(frame, _TwoBoxDet(), [(320, 220, 50, 50)])
    bboxes = [d["bbox"] for d in out]
    # both distinct full-frame boxes preserved (never merged away)...
    assert [100, 100, 30, 30] in bboxes
    assert [105, 105, 30, 30] in bboxes
    # ...plus the novel ROI detection added
    assert len(out) == 3
