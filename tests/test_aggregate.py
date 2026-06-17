import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from validate import aggregate, build_report


def _scored(assigned, region_idx, score, bbox=(0, 0, 5, 5)):
    return {"bbox": bbox, "score": score,
            "assigned": assigned, "region_idx": region_idx}


def test_aggregate_targets_negatives_and_missed():
    # frame 0: one target hit (max of two segs), one distractor hit, one bg
    regions0 = [{"bbox": (0, 0, 10, 10), "label": "target"},
                {"bbox": (50, 50, 10, 10), "label": "distractor"}]
    scored0 = [_scored("target", 0, 0.6), _scored("target", 0, 0.9),
               _scored("distractor", 1, 0.4), _scored("background", None, 0.2)]
    # frame 1: target present but NOT segmented (missed); no scored target
    regions1 = [{"bbox": (0, 0, 10, 10), "label": "target"}]
    scored1 = []
    agg = aggregate([("frame0", regions0, scored0),
                     ("frame1", regions1, scored1)])
    assert agg["n_targets"] == 2
    assert agg["missed"] == 1
    assert sorted(agg["target_scores"]) == [0.9]      # max of the two segs
    # negatives: one per distractor region (0.4) + each background (0.2)
    assert sorted(agg["neg_scores"]) == [0.2, 0.4]
    # each negative carries its source frame
    assert {it["source"] for it in agg["neg_items"]} == {"frame0"}


def test_build_report_recommends_separate_thresholds():
    agg = {"target_scores": [0.9, 0.85, 0.8], "n_targets": 3, "missed": 0,
           "neg_scores": [0.1, 0.2, 0.49], "neg_items": []}
    rep = build_report(agg, strict=0.78, loose=0.48,
                       target_fpr=0.0, target_recall=0.95)
    assert rep["recommended"]["strict"] > 0.49        # above max negative
    assert rep["recommended"]["loose"] <= 0.8         # keeps >=95% recall
    assert rep["auc"] == 1.0
    assert rep["missed"] == 0 and rep["n_targets"] == 3


def test_build_report_warns_when_recommended_strict_below_loose():
    # clean separation: distractors low, targets high -> FPR met far below the
    # recall line, so rec strict < rec loose (band ordering not jointly enforced)
    agg = {"target_scores": [0.9, 0.9], "n_targets": 2, "missed": 0,
           "neg_scores": [0.1, 0.1], "neg_items": []}
    rep = build_report(agg, strict=0.78, loose=0.48,
                       target_fpr=0.0, target_recall=0.95)
    assert rep["recommended"]["strict"] < rep["recommended"]["loose"]
    assert rep["warnings"]
