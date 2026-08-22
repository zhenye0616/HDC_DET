"""Motion-seed ablation evaluator.

For each approach's proposals per clip:
  1. IoU of each proposed box vs the GT bbox at that sampled row
     (GT = SAM2's own boxes from the validated 100%-pickup runs).
  2. (--sam2) end-to-end: seed vp_probe.py --hdc with the best proposal and
     compare pickup/verdicts/scores against the GT reference summary.

Usage:
  uv run python footage/runs/motion_seed_ablation/eval.py \
      --proposals-root <scratch>/motion_ablation [--sam2]
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))

CLIPS = ["shahed_136", "gta_042", "gta_106"]
CLIP_FILES = {
    "shahed_136": "footage/clips/real/shahed_136.mp4",
    "gta_042": "footage/clips/synthetic/gta_shahed_042-049.mp4",
    "gta_106": "footage/clips/synthetic/gta_shahed_106-113.mp4",
}


def iou_xyxy_vs_xywh(box_xyxy, gt_xywh):
    ax1, ay1, ax2, ay2 = box_xyxy
    gx, gy, gw, gh = gt_xywh
    bx1, by1, bx2, by2 = gx, gy, gx + gw, gy + gh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    b = gw * gh
    return inter / (a + b - inter) if inter else 0.0


def gt_bbox_at_row(gt, row):
    for f in gt["frames"]:
        if f["row"] == row:
            return f["bbox_xywh"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proposals-root", required=True,
                    help="dir containing <approach>/proposals_<clip>.json")
    ap.add_argument("--sam2", action="store_true",
                    help="also run vp_probe end-to-end on each best proposal")
    args = ap.parse_args()

    approaches = sorted(d for d in os.listdir(args.proposals_root)
                        if os.path.isdir(os.path.join(args.proposals_root, d)))
    results = {}
    for appr in approaches:
        results[appr] = {}
        for clip in CLIPS:
            gt = json.load(open(os.path.join(HERE, "gt", clip + ".json")))
            pf = os.path.join(args.proposals_root, appr,
                              f"proposals_{clip}.json")
            if not os.path.exists(pf):
                results[appr][clip] = {"error": "no proposals file"}
                continue
            props = json.load(open(pf))["proposals"]
            scored = []
            for p in props:
                g = gt_bbox_at_row(gt, p["row"])
                scored.append({
                    "row": p["row"], "box": p["box"],
                    "confidence": p.get("confidence"),
                    "gt_bbox_xywh": g,
                    "gt_visible": g is not None,
                    "iou": iou_xyxy_vs_xywh(p["box"], g) if g else 0.0,
                })
            best = max(scored, key=lambda s: s["iou"]) if scored else None
            entry = {"proposals": scored, "best_iou": best["iou"] if best else 0.0,
                     "gt_reference": gt["quality_reference"]}
            if args.sam2 and props:
                top = props[0]  # rank-1 proposal, as a live system would use
                out = os.path.join(HERE, "eval", f"{clip}_{appr}")
                cmd = [sys.executable, os.path.join(REPO, "scripts/vp_probe.py"),
                       "--video", os.path.join(REPO, CLIP_FILES[clip]),
                       "--fps", "6", "--max-long-side", "1024",
                       "--seed-frame", str(top["row"]),
                       "--seed-box", *[str(float(v)) for v in top["box"]],
                       "--hdc", "--out-dir", out]
                r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
                if r.returncode == 0:
                    s = json.load(open(os.path.join(out, "vp_run.json")))["summary"]
                    entry["sam2_seeded_by_rank1"] = {
                        "pickup_pct": s["pickup_pct"],
                        "hdc": s.get("hdc"),
                    }
                else:
                    entry["sam2_seeded_by_rank1"] = {"error": r.stderr[-400:]}
            results[appr][clip] = entry

    out_path = os.path.join(HERE, "ablation_results.json")
    json.dump(results, open(out_path, "w"), indent=1)
    # compact table
    print(f"{'approach':<12} {'clip':<12} {'best IoU':>8}  rank1-row  sam2 pickup / strict-loose-rej")
    for appr in approaches:
        for clip in CLIPS:
            e = results[appr][clip]
            if "error" in e:
                print(f"{appr:<12} {clip:<12} {e['error']}")
                continue
            s2 = e.get("sam2_seeded_by_rank1") or {}
            hdc = (s2.get("hdc") or {}).get("verdicts", {})
            hs = f"{s2.get('pickup_pct','-')}% / {hdc.get('MATCH_STRICT',0)}-{hdc.get('MATCH_LOOSE',0)}-{hdc.get('REJECT',0)}" if s2 and "error" not in s2 else (s2.get("error","")[:40] if s2 else "")
            r1 = e["proposals"][0]["row"] if e["proposals"] else "-"
            print(f"{appr:<12} {clip:<12} {e['best_iou']:>8.3f}  {r1:>9}  {hs}")
    print(f"\nfull results -> {out_path}")


if __name__ == "__main__":
    main()
