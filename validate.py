"""Validation gate: run the live path over labeled data, measure score
separation, recommend thresholds, list systematic false positives.

Report-only - never edits hdc.py or writes thresholds into code.

Run:
  uv run python validate.py --dataset synthetic
  uv run python validate.py --dataset real --dir <d> --labels <labels.json>
      [--device mps|cpu] [--out validation]
      [--pred-iou 0.88] [--stability 0.92]
      [--target-fpr 0.01] [--target-recall 0.95]
"""

import argparse
import json
import os

import numpy as np

from hdc import Bank, STRICT_THRESHOLD, LOOSE_THRESHOLD
from metrics import (roc_auc, recall_at, fpr_at, recommend_strict,
                     recommend_loose, youden_j)


def aggregate(frames):
    """frames: list of (source, regions, scored). Returns the pure aggregation
    dict. Negative-observation unit (one definition): one max-scoring segment
    per distractor region + each background segment. Each negative keeps its
    source frame for reporting."""
    target_scores, neg_scores, neg_items = [], [], []
    n_targets, missed = 0, 0
    for source, regions, scored in frames:
        per_region = {}      # region_idx -> (score, bbox)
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
    """Pure: turn the aggregation into metrics + recommended thresholds."""
    ts, neg = agg["target_scores"], agg["neg_scores"]
    n = agg["n_targets"]
    seg_recall = (len(ts) / n) if n else float("nan")
    # Per-band FPR (denominator = all negatives): strict band is score >= strict;
    # loose band is loose <= score < strict. Distinct from the cumulative
    # threshold FPR (fpr_at) used to recommend the strict line.
    neg_arr = np.asarray(neg, dtype=float)
    if neg_arr.size:
        strict_band_fpr = float(np.mean(neg_arr >= strict))
        loose_band_fpr = float(np.mean((neg_arr >= loose) & (neg_arr < strict)))
    else:
        strict_band_fpr = loose_band_fpr = float("nan")
    rec_strict = recommend_strict(neg, target_fpr)
    rec_loose = recommend_loose(ts, n, target_recall)
    warnings = []
    if not (np.isnan(rec_strict) or np.isnan(rec_loose)) \
            and rec_strict < rec_loose:
        warnings.append(
            f"recommended strict ({rec_strict:.3f}) < loose ({rec_loose:.3f}): "
            "the target-FPR and target-recall criteria are each satisfied "
            "independently and do not jointly enforce strict >= loose (here the "
            "FPR criterion is met well below the recall criterion). Reported "
            "as-computed, NOT reordered; if both bands are wanted, pick a strict "
            "cutoff >= the loose cutoff.")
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


def _write_md(path, rep):
    r = rep["recommended"]
    lines = [
        "# Validation gate report", "",
        f"- targets: {rep['n_targets']} (missed/unsegmented: {rep['missed']})",
        f"- AUC (target vs distractor): {rep['auc']:.4f}",
        f"- current thresholds: strict {rep['current']['strict']}, "
        f"loose {rep['current']['loose']}",
        f"- operational recall: strict "
        f"{rep['operational_recall']['strict']:.3f}, "
        f"loose {rep['operational_recall']['loose']:.3f}",
        f"- distractor FPR by band: strict {rep['fpr_band']['strict']:.3f}, "
        f"loose {rep['fpr_band']['loose']:.3f}",
        f"- recommended: strict {r['strict']:.3f} (by target-FPR), "
        f"loose {r['loose']:.3f} (by target-recall), "
        f"Youden-J {r['youden_j']:.3f}",
    ]
    for w in rep["warnings"]:
        lines.append(f"- WARNING: {w}")
    lines += ["", f"## Systematic false positives "
              f"({len(rep['false_positives'])})"]
    for it in rep["false_positives"]:
        lines.append(f"- {it['score']:.3f}  {it['kind']}  bbox {it['bbox']}  "
                     f"frame {it['source']}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _plots(out_dir, agg, rep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = np.asarray(agg["target_scores"], dtype=float)
    neg = np.asarray(agg["neg_scores"], dtype=float)

    fig, ax = plt.subplots()
    allv = (np.concatenate([v for v in (ts, neg) if v.size])
            if (ts.size or neg.size) else np.array([0.0, 1.0]))
    lo, hi = min(0.0, float(allv.min())), max(1.0, float(allv.max()))
    bins = np.linspace(lo, hi, 41)
    if ts.size:
        ax.hist(ts, bins=bins, alpha=0.6, label="targets")
    if neg.size:
        ax.hist(neg, bins=bins, alpha=0.6, label="distractors")
    for x, ls, lab in [(rep["current"]["strict"], "-", "strict"),
                       (rep["current"]["loose"], "--", "loose"),
                       (rep["recommended"]["strict"], ":", "rec strict"),
                       (rep["recommended"]["loose"], "-.", "rec loose")]:
        if not np.isnan(x):
            ax.axvline(x, linestyle=ls, color="k", linewidth=1, label=lab)
    ax.set_xlabel("score")
    ax.set_ylabel("count")
    ax.legend(fontsize=7)
    fig.savefig(os.path.join(out_dir, "score_hist.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots()
    cands = np.unique(np.concatenate([ts, neg])) if (ts.size and neg.size) \
        else np.array([0.0, 1.0])
    tpr = [float(np.mean(ts >= t)) if ts.size else 0.0 for t in cands]
    fpr = [float(np.mean(neg >= t)) if neg.size else 0.0 for t in cands]
    order = np.argsort(fpr)
    ax.plot(np.asarray(fpr)[order], np.asarray(tpr)[order], marker=".")

    def _op(t):  # operating point (FPR, TPR) at threshold t
        return (float(np.mean(neg >= t)) if neg.size else 0.0,
                float(np.mean(ts >= t)) if ts.size else 0.0)

    for t, lab, mk in [(rep["current"]["strict"], "cur strict", "o"),
                       (rep["current"]["loose"], "cur loose", "s"),
                       (rep["recommended"]["strict"], "rec strict", "^"),
                       (rep["recommended"]["loose"], "rec loose", "v")]:
        if not np.isnan(t):
            fx, tx = _op(t)
            ax.scatter([fx], [tx], marker=mk, label=lab, zorder=3)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title(f"ROC (AUC {rep['auc']:.3f})")
    ax.legend(fontsize=7)
    fig.savefig(os.path.join(out_dir, "roc.png"), dpi=120)
    plt.close(fig)


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["synthetic", "real"],
                    default="synthetic")
    ap.add_argument("--dir", default=None, help="real image dir")
    ap.add_argument("--labels", default=None, help="real labels.json")
    ap.add_argument("--out", default="validation")
    ap.add_argument("--device", default=None)
    ap.add_argument("--pred-iou", type=float, default=0.88)
    ap.add_argument("--stability", type=float, default=0.92)
    ap.add_argument("--target-fpr", type=float, default=0.01)
    ap.add_argument("--target-recall", type=float, default=0.95)
    args = ap.parse_args()

    from segment_anything import sam_model_registry
    import detect  # noqa: F401  (MPS float64 monkeypatch)
    from evalcore import score_frame
    from dataset import synthetic_frames, real_frames

    device = args.device or ("mps" if torch.backends.mps.is_available()
                             else "cpu")
    bank = Bank.load("bank.npz")
    sam = sam_model_registry["vit_b"](
        checkpoint="checkpoints/sam_vit_b_01ec64.pth")
    sam.to(device)

    if args.dataset == "synthetic":
        frames = synthetic_frames()
    else:
        if not (args.dir and args.labels):
            ap.error("--dataset real requires --dir and --labels")
        frames = real_frames(args.dir, args.labels,
                             {"pred_iou": args.pred_iou,
                              "stability": args.stability})

    measured = []
    for lf in frames:
        scored = score_frame(lf, sam, bank)
        measured.append((lf.source, lf.regions, scored))
        print(f"measured {lf.source}: {len(scored)} scored segments")

    agg = aggregate(measured)
    rep = build_report(agg, STRICT_THRESHOLD, LOOSE_THRESHOLD,
                       args.target_fpr, args.target_recall)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump({"report": rep, "target_scores": agg["target_scores"],
                   "neg_scores": agg["neg_scores"]}, f, indent=1)
    _write_md(os.path.join(args.out, "report.md"), rep)
    _plots(args.out, agg, rep)
    print(f"\nAUC {rep['auc']:.4f} | recommended strict "
          f"{rep['recommended']['strict']:.3f} loose "
          f"{rep['recommended']['loose']:.3f} -> {args.out}/")


if __name__ == "__main__":
    main()
