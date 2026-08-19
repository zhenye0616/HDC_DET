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


def aggregate(frames):
    """Aggregate scored frame regions into target and negative score sets.

    `frames` is an iterable of `(source, regions, scored)` where `regions`
    are labeled boxes and `scored` items have `assigned`, `region_idx`, `score`,
    and `bbox`. Negative observations are one max-scoring segment per
    distractor region plus each background segment.
    """
    target_scores, neg_scores, neg_items = [], [], []
    n_targets, missed = 0, 0
    for source, regions, scored in frames:
        per_region = {}
        backgrounds = []
        for s in scored:
            if s["assigned"] in ("target", "distractor"):
                k = s["region_idx"]
                if k not in per_region or s["score"] > per_region[k][0]:
                    per_region[k] = (s["score"], s["bbox"])
            elif s["assigned"] == "background":
                backgrounds.append((s["score"], s["bbox"]))
        for i, r in enumerate(regions):
            if r["label"] == "target":
                n_targets += 1
                if i in per_region:
                    target_scores.append(per_region[i][0])
                else:
                    missed += 1
            elif r["label"] == "distractor" and i in per_region:
                sc, bb = per_region[i]
                neg_scores.append(sc)
                neg_items.append({"score": sc, "bbox": list(bb),
                                  "source": source, "kind": "distractor"})
        for sc, bb in backgrounds:
            neg_scores.append(sc)
            neg_items.append({"score": sc, "bbox": list(bb),
                              "source": source, "kind": "background"})
    return {"target_scores": target_scores, "n_targets": n_targets,
            "missed": missed, "neg_scores": neg_scores, "neg_items": neg_items}


def build_report(agg, strict, loose, target_fpr, target_recall):
    """Turn aggregated scores into metrics and recommended thresholds."""
    ts, neg = agg["target_scores"], agg["neg_scores"]
    n = agg["n_targets"]
    seg_recall = (len(ts) / n) if n else float("nan")
    neg_arr = np.asarray(neg, dtype=float)
    if neg_arr.size:
        strict_band_fpr = float(np.mean(neg_arr >= strict))
        loose_band_fpr = float(np.mean((neg_arr >= loose) & (neg_arr < strict)))
    else:
        strict_band_fpr = loose_band_fpr = float("nan")
    rec_strict = recommend_strict(neg, target_fpr)
    rec_loose = recommend_loose(ts, n, target_recall)
    warnings = []
    if not (np.isnan(rec_strict) or np.isnan(rec_loose)) and rec_strict < rec_loose:
        warnings.append(
            f"recommended strict ({rec_strict:.3f}) < loose ({rec_loose:.3f}): "
            "target-FPR and target-recall criteria are satisfied independently.")
    return {
        "n_targets": n,
        "missed": agg["missed"],
        "auc": roc_auc(ts, neg),
        "current": {"strict": strict, "loose": loose},
        "operational_recall": {
            "strict": recall_at(ts, strict, n),
            "loose": recall_at(ts, loose, n)},
        "segmentation_recall": seg_recall,
        "score_recall_given_segmented": {
            "strict": (float(np.mean(np.asarray(ts) >= strict))
                       if ts else float("nan")),
            "loose": (float(np.mean(np.asarray(ts) >= loose))
                      if ts else float("nan"))},
        "fpr_band": {"strict": strict_band_fpr, "loose": loose_band_fpr},
        "fpr_threshold": {"strict": fpr_at(neg, strict),
                          "loose": fpr_at(neg, loose)},
        "recommended": {
            "strict": rec_strict,
            "loose": rec_loose,
            "youden_j": youden_j(ts, neg)},
        "warnings": warnings,
        "false_positives": sorted(
            [it for it in agg["neg_items"] if it["score"] >= loose],
            key=lambda it: -it["score"]),
    }
