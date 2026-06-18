import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from temporal_eval import score_tracking


def test_score_tracking_perfect_no_switches():
    # two GT tracks moving; predicted ids constant and IoU-aligned
    gt = [[{"id": 0, "bbox": (0, 0, 10, 10)}, {"id": 1, "bbox": (100, 0, 10, 10)}],
          [{"id": 0, "bbox": (5, 0, 10, 10)}, {"id": 1, "bbox": (105, 0, 10, 10)}]]
    pred = [[{"id": 7, "bbox": (0, 0, 10, 10)}, {"id": 9, "bbox": (100, 0, 10, 10)}],
            [{"id": 7, "bbox": (5, 0, 10, 10)}, {"id": 9, "bbox": (105, 0, 10, 10)}]]
    r = score_tracking(gt, pred)
    assert r["id_switches"] == 0 and r["gt_tracks"] == 2 and r["recall"] == 1.0


def test_score_tracking_counts_a_switch():
    gt = [[{"id": 0, "bbox": (0, 0, 10, 10)}],
          [{"id": 0, "bbox": (5, 0, 10, 10)}]]
    pred = [[{"id": 1, "bbox": (0, 0, 10, 10)}],
            [{"id": 2, "bbox": (5, 0, 10, 10)}]]   # pred id flips for same GT track
    assert score_tracking(gt, pred)["id_switches"] == 1
