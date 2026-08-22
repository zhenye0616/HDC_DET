#!/usr/bin/env python3
"""Motion-only seed-box proposer (BLIND ablation).

Classical CV only: consecutive-frame differencing + morphology + blob
analysis. No ML models, no per-clip tuning. ONE parameter set for all clips.

Given a video, proposes up to 3 candidate seed boxes (rectangles likely to
contain a small flying object) inside the seeding window (sampled rows 0..11).

Sampling contract (must match the downstream evaluator EXACTLY):
    cap = cv2.VideoCapture(video)
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(native / 6.0))          # fps = 6
    # keep source frames where idx % step == 0 -> "row" = position in seq
    # resize each kept frame so its LONG side <= 1024 via cv2.INTER_AREA
All proposal coords are pixels in this processed (sampled + resized) space.
"""

import argparse
import json
import cv2
import numpy as np

# --- sampling contract (fixed, per the evaluator) -------------------------
TARGET_FPS = 6.0
MAX_LONG_SIDE = 1024
SEED_WINDOW = 12          # propose only in sampled rows 0..11
EXTRA_ROWS = 2            # collect a couple extra so 3-frame diff works at row 11

# --- proposer parameters (ONE set for all clips) --------------------------
BLUR_KSIZE = 3            # gaussian denoise before differencing
DIFF_THR_K = 4.0          # threshold = mean + k*std of the diff image
DIFF_THR_FLOOR = 12       # never threshold below this (kills sensor noise)
DIFF_THR_CEIL = 60        # never threshold above this (keep faint targets)
OPEN_KSIZE = 3            # morphological opening: remove speckle
CLOSE_KSIZE = 5           # morphological closing: consolidate a fragmented blob
MIN_AREA_PX = 6           # blobs smaller than this are noise
MAX_AREA_FRAC = 0.04      # blobs larger than this frac of frame -> not a small flyer
BOX_MARGIN_FRAC = 0.25    # expand tight blob bbox by this fraction (min a few px)
BOX_MARGIN_MIN = 4        # pixels
NMS_IOU = 0.3             # suppress near-duplicate candidates across rows
MAX_PROPOSALS = 3


def resize_long_side(frame, max_long=MAX_LONG_SIDE):
    h, w = frame.shape[:2]
    long_side = max(h, w)
    if long_side <= max_long:
        return frame
    scale = max_long / float(long_side)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def sample_frames(video, n_rows):
    """Sample per the contract; return up to n_rows processed frames."""
    cap = cv2.VideoCapture(video)
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(native / TARGET_FPS))
    frames = []
    idx = 0
    while True:
        ret, f = cap.read()
        if not ret:
            break
        if idx % step == 0:
            frames.append(resize_long_side(f))
            if len(frames) >= n_rows:
                break
        idx += 1
    cap.release()
    return frames


def gray_blur(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if BLUR_KSIZE > 1:
        g = cv2.GaussianBlur(g, (BLUR_KSIZE, BLUR_KSIZE), 0)
    return g


def threshold_diff(diff):
    """Adaptive threshold on a diff image, clamped to a sane band."""
    m = float(diff.mean())
    s = float(diff.std())
    thr = m + DIFF_THR_K * s
    thr = max(DIFF_THR_FLOOR, min(DIFF_THR_CEIL, thr))
    _, mask = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)
    return mask.astype(np.uint8)


def motion_mask(grays, r):
    """Isolate the object at row r.

    Three-frame differencing (AND of diff(r-1,r) and diff(r,r+1)) localizes a
    moving object to its position at the middle frame, giving tight per-frame
    boxes. Falls back to a two-frame diff at the window edges.
    """
    n = len(grays)
    if 0 < r < n - 1:
        d1 = cv2.absdiff(grays[r - 1], grays[r])
        d2 = cv2.absdiff(grays[r], grays[r + 1])
        m1 = threshold_diff(d1)
        m2 = threshold_diff(d2)
        mask = cv2.bitwise_and(m1, m2)
        diffval = cv2.min(d1, d2)
    elif r == 0 and n >= 2:
        d = cv2.absdiff(grays[0], grays[1])
        mask = threshold_diff(d)
        diffval = d
    elif r == n - 1 and n >= 2:
        d = cv2.absdiff(grays[r - 1], grays[r])
        mask = threshold_diff(d)
        diffval = d
    else:
        return None, None

    if OPEN_KSIZE > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KSIZE, OPEN_KSIZE))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    if CLOSE_KSIZE > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_KSIZE, CLOSE_KSIZE))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask, diffval


def blob_candidates(mask, diffval, frame_area):
    """Connected components -> scored candidate boxes for one row."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    max_area = MAX_AREA_FRAC * frame_area
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < MIN_AREA_PX or area > max_area:
            continue
        bbox_area = w * h
        fill = area / float(bbox_area) if bbox_area else 0.0
        # motion strength: mean diff magnitude over the blob pixels
        comp = labels[y:y + h, x:x + w] == i
        strength = float(diffval[y:y + h, x:x + w][comp].mean()) if comp.any() else 0.0
        # aspect penalty: extreme slivers are usually terrain/parallax edges
        ar = max(w, h) / float(max(1, min(w, h)))
        aspect_pen = 1.0 if ar <= 4.0 else max(0.2, 4.0 / ar)
        # small-is-good: flying targets are compact; taper as area grows
        size_pref = 1.0 / (1.0 + area / (0.004 * frame_area))
        score = (strength / 255.0) * (0.3 + 0.7 * fill) * aspect_pen * (0.4 + 0.6 * size_pref)
        out.append({"box": [int(x), int(y), int(x + w), int(y + h)], "score": float(score)})
    return out


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    aa = (ax2 - ax1) * (ay2 - ay1)
    ba = (bx2 - bx1) * (by2 - by1)
    return inter / float(aa + ba - inter)


def add_margin(box, W, H):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    mx = max(BOX_MARGIN_MIN, int(round(w * BOX_MARGIN_FRAC)))
    my = max(BOX_MARGIN_MIN, int(round(h * BOX_MARGIN_FRAC)))
    return [max(0, x1 - mx), max(0, y1 - my), min(W, x2 + mx), min(H, y2 + my)]


def propose(video):
    frames = sample_frames(video, SEED_WINDOW + EXTRA_ROWS)
    if len(frames) < 2:
        return {"video": video, "proposals": []}
    H, W = frames[0].shape[:2]
    frame_area = float(H * W)
    grays = [gray_blur(f) for f in frames]

    cands = []
    n_rows = min(SEED_WINDOW, len(frames))
    for r in range(n_rows):          # propose only within rows 0..11
        mask, diffval = motion_mask(grays, r)
        if mask is None:
            continue
        for c in blob_candidates(mask, diffval, frame_area):
            c["row"] = r
            cands.append(c)

    cands.sort(key=lambda c: c["score"], reverse=True)

    # NMS across rows: keep strongest, drop near-duplicate locations
    kept = []
    for c in cands:
        if any(iou(c["box"], k["box"]) > NMS_IOU for k in kept):
            continue
        kept.append(c)
        if len(kept) >= MAX_PROPOSALS:
            break

    smax = kept[0]["score"] if kept else 1.0
    proposals = []
    for c in kept:
        proposals.append({
            "row": int(c["row"]),
            "box": add_margin(c["box"], W, H),
            "confidence": round(float(c["score"] / smax) if smax > 0 else 0.0, 4),
        })
    return {"video": video, "proposals": proposals}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    result = propose(args.video)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
