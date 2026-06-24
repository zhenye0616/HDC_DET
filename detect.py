"""Runtime detection path: SAM front end -> HDC bank matching.

Stage 1: SAM (vit_b) automatic mask generation segments the whole frame,
class-agnostically. Stage 2: each segment mask is normalized and queried
against the HDC memory bank; the strict/loose thresholds grade the result.

Run:  uv run python detect.py --image frame.jpg [--out annotated.png]
          [--device cuda|mps|cpu] [--min-area 40] [--max-frac 0.5]

Prints one line per candidate segment and saves an annotated image
(green = MATCH_STRICT, orange = MATCH_LOOSE; rejects drawn thin gray).
"""

import argparse
import json
import time

import numpy as np
import torch
from PIL import Image, ImageDraw
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide

from hdc import Bank

# SAM emits float64 point coords, which the MPS backend cannot ingest.
_orig_apply_coords = ResizeLongestSide.apply_coords
ResizeLongestSide.apply_coords = (
    lambda self, coords, original_size:
    _orig_apply_coords(self, coords, original_size).astype(np.float32))

CHECKPOINT = "checkpoints/sam_vit_b_01ec64.pth"
COLORS = {"MATCH_STRICT": (0, 200, 0), "MATCH_LOOSE": (255, 140, 0),
          "REJECT": (130, 130, 130)}


def pick_device(preferred=None):
    """Best available torch device: CUDA > Apple Metal (MPS) > CPU.
    A truthy `preferred` (e.g. an explicit --device flag) always wins."""
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_sam_model(device):
    sam = sam_model_registry["vit_b"](checkpoint=CHECKPOINT)
    sam.to(device)
    return sam


def make_mask_generator(model, pred_iou=0.7, stability=0.85, points_per_side=32):
    # points_per_side is the dominant cost knob: SAM decode scales with its
    # square (encode is a fixed ~0.4s). 32->16 is ~3x faster but samples a
    # sparser seed grid, so validate small-target recall before lowering it.
    return SamAutomaticMaskGenerator(
        model,
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou,       # lenient: small/low-contrast targets
        stability_score_thresh=stability,
        min_mask_region_area=0,
    )


def build_sam(device, pred_iou=0.7, stability=0.85, points_per_side=32):
    return make_mask_generator(build_sam_model(device), pred_iou, stability,
                               points_per_side=points_per_side)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None,
                    help="cuda|mps|cpu (default: best available)")
    ap.add_argument("--min-area", type=int, default=40,
                    help="ignore segments smaller than this (px)")
    ap.add_argument("--max-frac", type=float, default=0.5,
                    help="ignore segments covering more than this frame "
                         "fraction (background)")
    ap.add_argument("--json", default=None, help="write results JSON here")
    ap.add_argument("--pred-iou", type=float, default=0.7)
    ap.add_argument("--stability", type=float, default=0.85)
    ap.add_argument("--points-per-side", type=int, default=32,
                    help="SAM seed grid; 16 is ~3x faster, validate recall")
    args = ap.parse_args()

    img = Image.open(args.image).convert("RGB")
    arr = np.asarray(img)
    frame_area = arr.shape[0] * arr.shape[1]

    t0 = time.time()
    gen = build_sam(pick_device(args.device), args.pred_iou, args.stability,
                    points_per_side=args.points_per_side)
    masks = gen.generate(arr)
    t_sam = time.time() - t0

    bank = Bank.load("bank.npz")
    results = []
    t0 = time.time()
    for m in masks:
        area = int(m["area"])
        if area < args.min_area or area > args.max_frac * frame_area:
            continue
        q = bank.query(m["segmentation"])
        if q is None:
            continue
        score, verdict, pose = q
        x, y, w, h = [int(v) for v in m["bbox"]]
        results.append({"bbox": [x, y, w, h], "area": area,
                        "score": round(score, 4), "verdict": verdict,
                        "pose": list(pose)})
    t_hdc = time.time() - t0
    results.sort(key=lambda r: -r["score"])

    print(f"SAM ({args.device}): {len(masks)} raw segments in {t_sam:.1f}s | "
          f"HDC: {len(results)} candidates in {t_hdc:.2f}s")
    for r in results:
        print(f"  {r['verdict']:12s} score {r['score']:.3f}  "
              f"bbox {r['bbox']}  area {r['area']}  "
              f"pose y{r['pose'][0]:.0f} p{r['pose'][1]:.0f} "
              f"r{r['pose'][2]:.0f}")

    if args.out:
        d = ImageDraw.Draw(img)
        for r in sorted(results, key=lambda r: r["verdict"] == "REJECT",
                        reverse=True):  # draw rejects first, matches on top
            x, y, w, h = r["bbox"]
            c = COLORS[r["verdict"]]
            wd = 1 if r["verdict"] == "REJECT" else 3
            d.rectangle((x, y, x + w, y + h), outline=c, width=wd)
            if r["verdict"] != "REJECT":
                d.text((x, max(0, y - 12)), f"{r['score']:.2f}", fill=c)
        img.save(args.out)
        print(f"annotated image -> {args.out}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
