import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import math
from metrics import (roc_auc, recall_at, fpr_at, recommend_strict,
                     recommend_loose, youden_j)


def test_roc_auc_perfect_and_empty():
    assert roc_auc([0.8, 0.9], [0.1, 0.2]) == 1.0
    assert roc_auc([0.5], [0.5]) == 0.5          # all ties -> 0.5
    assert math.isnan(roc_auc([], [0.1]))


def test_recall_counts_missed_in_denominator():
    # 3 segmented target scores, but 5 total targets (2 missed)
    assert recall_at([0.9, 0.8, 0.3], 0.5, n_targets=5) == 2 / 5


def test_fpr_at():
    assert fpr_at([0.1, 0.6, 0.9], 0.5) == 2 / 3


def test_recommend_strict_smallest_cutoff_under_fpr():
    # negatives; want FPR <= 0.0 -> cutoff just above the max negative
    neg = [0.1, 0.2, 0.49]
    thr = recommend_strict(neg, target_fpr=0.0)
    assert fpr_at(neg, thr) == 0.0 and thr > 0.49


def test_recommend_loose_largest_cutoff_meeting_recall():
    ts = [0.9, 0.8, 0.5, 0.4]
    thr = recommend_loose(ts, n_targets=4, target_recall=0.75)  # need >=3 of 4
    assert recall_at(ts, thr, 4) >= 0.75 and thr <= 0.5


def test_youden_j_picks_separating_threshold():
    thr = youden_j([0.8, 0.9], [0.1, 0.2])
    assert 0.2 < thr <= 0.8
