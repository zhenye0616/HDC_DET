"""Pure scoring metrics for the validation gate. numpy only - no torch/SAM."""

import numpy as np


def roc_auc(pos, neg):
    """Mann-Whitney AUC; ties count as 0.5. NaN if either set is empty."""
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    equal = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * equal) / (pos.size * neg.size))


def recall_at(target_scores, thr, n_targets):
    """Operational recall: (target scores >= thr) / n_targets, where
    n_targets includes missed (unsegmented) targets. NaN if n_targets == 0."""
    if n_targets == 0:
        return float("nan")
    return float(np.sum(np.asarray(target_scores, dtype=float) >= thr)
                 / n_targets)


def fpr_at(neg_scores, thr):
    """Fraction of negative observations scoring >= thr. NaN if none."""
    neg = np.asarray(neg_scores, dtype=float)
    if neg.size == 0:
        return float("nan")
    return float(np.sum(neg >= thr) / neg.size)


def recommend_strict(neg_scores, target_fpr):
    """Smallest cutoff whose FPR <= target_fpr (high-precision line)."""
    neg = np.asarray(neg_scores, dtype=float)
    if neg.size == 0:
        return float("nan")
    cands = np.unique(np.concatenate([neg, neg + 1e-9]))
    feasible = [float(t) for t in cands if fpr_at(neg, t) <= target_fpr]
    return min(feasible) if feasible else float("nan")


def recommend_loose(target_scores, n_targets, target_recall):
    """Largest cutoff whose operational recall >= target_recall."""
    ts = np.asarray(target_scores, dtype=float)
    if ts.size == 0 or n_targets == 0:
        return float("nan")
    cands = np.unique(np.concatenate([ts, ts - 1e-9]))
    feasible = [float(t) for t in cands
                if recall_at(ts, t, n_targets) >= target_recall]
    return max(feasible) if feasible else float("nan")


def youden_j(pos, neg):
    """Threshold maximizing TPR - FPR. NaN if either set is empty."""
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    cands = np.unique(np.concatenate([pos, neg]))
    best_j, best_t = -np.inf, float("nan")
    for t in cands:
        j = np.mean(pos >= t) - np.mean(neg >= t)
        if j > best_j:
            best_j, best_t = j, float(t)
    return best_t
