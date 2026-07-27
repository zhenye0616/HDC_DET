"""Guarded silhouette refinement for tiny targets ("what SAM sees" sprint).

At sub-16px, SAM2's decoder hugs the blurred boundary and returns a convex
blob; a plain intensity threshold inside SAM's own box recovers the real
airframe outline. This module conditions the silhouette handed to the HDC
bank — SAM's mask stays the tracked/displayed object, and the bank still
makes every identification decision, so the two-stage detection contract is
unchanged.

Recipe validated 2026-07-17 on the frozen eval corpus plus downscaled-clip
generality runs (see footage/eval_corpus): refine iff the SAM mask long side
is under HDC_REFINE_MAX_PX AND contrast >= 25 AND the refined component
agrees with SAM (IoU >= 0.30, area ratio 0.3-3.0x); otherwise return the SAM
mask untouched. With the 16px gate the corpus A/B showed zero regressions and
zero confuser escalations. Refined masks must be verdict-ed with the stricter
HDC_REFINE_LOOSE floor (default 0.60): refined tiny helicopters reach 0.58 at
most, refined true drones clear 0.60 in 59% of frames.
"""
import os

import cv2
import numpy as np

# 0 disables refinement entirely.
REFINE_MAX_PX = int(os.environ.get("HDC_REFINE_MAX_PX", 16))
# Loose floor for refined masks (unrefined masks keep hdc.LOOSE_THRESHOLD).
REFINE_LOOSE = float(os.environ.get("HDC_REFINE_LOOSE", 0.60))

MIN_CONTRAST = 25.0
MIN_IOU = 0.30
AREA_BAND = (0.3, 3.0)
PAD = 4
SCALE = 8


def mask_long_side(mask):
    """Long side of the mask bbox in pixels, or 0 for an empty mask."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return 0
    return int(max(xs.max() - xs.min(), ys.max() - ys.min()) + 1)


def refine_silhouette(rgb, mask):
    """SAM localizes; intensity segments. Returns (mask_for_bank, used, why).

    ``mask_for_bank`` is the refined silhouette (in upscaled-crop space —
    fine for the bank, whose normalization is scale-invariant) when every
    guard passes, else the input mask unchanged. ``why`` names the guard that
    stopped refinement ("refined" on success).
    """
    if REFINE_MAX_PX <= 0:
        return mask, False, "disabled"
    long_side = mask_long_side(mask)
    if long_side == 0:
        return mask, False, "empty"
    if long_side >= REFINE_MAX_PX:
        return mask, False, "gated_off"

    ys, xs = np.nonzero(mask)
    y0, y1 = max(0, ys.min() - PAD), min(mask.shape[0], ys.max() + PAD + 1)
    x0, x1 = max(0, xs.min() - PAD), min(mask.shape[1], xs.max() + PAD + 1)
    gray = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    sub = mask[y0:y1, x0:x1]

    fg = float(gray[sub].mean())
    bgpix = gray[~sub]
    if bgpix.size == 0:
        return mask, False, "no_bg"
    bg = float(bgpix.mean())
    if abs(fg - bg) < MIN_CONTRAST:
        return mask, False, "low_contrast"

    s = SCALE
    while s > 1 and max(gray.shape) * s > 1024:
        s //= 2
    big = (cv2.resize(gray, (gray.shape[1] * s, gray.shape[0] * s),
                      interpolation=cv2.INTER_LANCZOS4) if s > 1 else gray)

    flag = cv2.THRESH_BINARY_INV if fg < bg else cv2.THRESH_BINARY
    _, th = cv2.threshold(big, 0, 255, flag + cv2.THRESH_OTSU)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    if n < 2:
        return mask, False, "no_cc"
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    refined = lab == k

    small = cv2.resize(refined.astype(np.uint8), (sub.shape[1], sub.shape[0]),
                       interpolation=cv2.INTER_NEAREST).astype(bool)
    union = (small | sub).sum()
    if union == 0 or (small & sub).sum() / union < MIN_IOU:
        return mask, False, "low_iou"
    ratio = small.sum() / max(1, sub.sum())
    if not (AREA_BAND[0] <= ratio <= AREA_BAND[1]):
        return mask, False, "area_jump"
    return refined, True, "refined"


def refined_verdict(score, verdict):
    """Re-apply the refined-regime loose floor to a bank verdict."""
    if verdict == "MATCH_LOOSE" and score < REFINE_LOOSE:
        return "REJECT"
    return verdict
