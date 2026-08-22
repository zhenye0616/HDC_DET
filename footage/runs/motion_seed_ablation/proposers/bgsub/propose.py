#!/usr/bin/env python3
"""Background-subtraction seed-box proposer (blind motion-only ablation).

Given a video, propose up to 3 candidate seed boxes likely to contain a small
flying object, using ONLY classical CV: MOG2 background subtraction + morphology
+ connected-component blob analysis + cross-row persistence clustering.

Sampling contract (must match the downstream evaluator exactly):
    native fps -> step = round(native / 6)  ; keep source frames idx % step == 0
    resize each kept frame so long side <= 1024 (INTER_AREA)
Proposals reference "rows" = position in the sampled sequence, restricted to the
seeding window rows 0..11. Coordinates are pixels in the processed frame space.

ONE parameter set for all clips. No per-clip tuning.
"""
import argparse
import json

import cv2
import numpy as np

# --- sampling contract (hardcoded per spec) ---
TARGET_FPS = 6.0
MAX_LONG_SIDE = 1024
SEED_WINDOW = 12  # rows 0..11 are the seeding window

# --- proposer parameters (single set, all clips) ---
MOG2_HISTORY = 120
# High varThreshold keeps only strong-contrast motion (a dark, hard-edged flying
# object against sky) and suppresses weak soft-edged cloud drift.
MOG2_VARTHRESH = 60.0
MIN_BLOB_AREA = 6          # px in processed frame; below = noise
MAX_AREA_FRAC = 0.12       # blob larger than this = likely global-motion region
MAX_ASPECT = 5.0           # reject sliver blobs
BOX_MARGIN = 4             # px padding around tight blob bbox
CLUSTER_RADIUS = 70        # px; a mover chains row-to-row (uses running-mean centroid)
PERSIST_W = 0.22           # per-extra-row reward: a real target persists, artifacts flash
PERSIST_CAP = 6            # cap the persistence bonus
ISO_RADIUS = 130           # px; neighbourhood used for the isolation score
ISO_K = 1600.0             # neighbour-area scale for the isolation falloff
MAX_PROPOSALS = 3


def sample_plan(cap):
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(native / TARGET_FPS))
    return step


def resize_long(frame):
    h, w = frame.shape[:2]
    long_side = max(h, w)
    if long_side <= MAX_LONG_SIDE:
        return frame, 1.0
    s = MAX_LONG_SIDE / float(long_side)
    out = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return out, s


def blob_quality(area, bw, bh, fill, frame_area, W, H, x, y):
    """Score a blob's drone-likeness in [0,1]-ish. Small + compact + interior."""
    area_frac = area / frame_area
    # size preference: favour small objects, in log space centred near ~0.002.
    lf = np.log10(max(area_frac, 1e-6))
    size_score = np.exp(-((lf - np.log10(0.002)) ** 2) / (2 * 0.9 ** 2))
    # compactness: bbox fill ratio (solid blobs beat scattered texture).
    fill_score = min(fill / 0.5, 1.0)
    # aspect: penalise slivers.
    aspect = max(bw, bh) / max(min(bw, bh), 1)
    aspect_score = 1.0 if aspect <= 2.5 else max(0.0, 1.0 - (aspect - 2.5) / (MAX_ASPECT - 2.5))
    # border penalty: pans/edges create foreground at the frame margin.
    touch = (x <= 1 or y <= 1 or (x + bw) >= W - 1 or (y + bh) >= H - 1)
    border_score = 0.35 if touch else 1.0
    return float(size_score * fill_score * aspect_score * border_score)


def detect_blobs(fg, frame_area, W, H):
    """Clean the foreground mask and return (quality, cx, cy, box) per blob."""
    fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]  # drop MOG2 shadows
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k3, iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k5, iterations=1)
    n, _, stats, cents = cv2.connectedComponentsWithStats(fg, connectivity=8)
    raw = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < MIN_BLOB_AREA:
            continue
        if area / frame_area > MAX_AREA_FRAC:
            continue
        fill = area / float(bw * bh)
        aspect = max(bw, bh) / max(min(bw, bh), 1)
        if aspect > MAX_ASPECT:
            continue
        q = blob_quality(area, bw, bh, fill, frame_area, W, H, x, y)
        if q <= 0:
            continue
        cx, cy = cents[i]
        raw.append({"q": q, "cx": float(cx), "cy": float(cy), "area": int(area),
                    "x": int(x), "y": int(y), "bw": int(bw), "bh": int(bh)})

    # Isolation: a lone compact mover in empty sky is drone-like; a blob buried
    # in a busy field of other foreground (drifting cloud texture) is not.
    out = []
    for b in raw:
        neigh = 0.0
        for o in raw:
            if o is b:
                continue
            if np.hypot(b["cx"] - o["cx"], b["cy"] - o["cy"]) <= ISO_RADIUS:
                neigh += o["area"]
        iso = float(np.exp(-neigh / ISO_K))
        q = b["q"] * (0.25 + 0.75 * iso)
        m = max(BOX_MARGIN, int(round(0.2 * max(b["bw"], b["bh"]))))
        x1 = max(0, b["x"] - m); y1 = max(0, b["y"] - m)
        x2 = min(W, b["x"] + b["bw"] + m); y2 = min(H, b["y"] + b["bh"] + m)
        out.append({"q": q, "cx": b["cx"], "cy": b["cy"],
                    "box": [int(x1), int(y1), int(x2), int(y2)], "area": b["area"]})
    return out, fg


def run(video, want_debug=False):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    step = sample_plan(cap)
    sub = cv2.createBackgroundSubtractorMOG2(
        history=MOG2_HISTORY, varThreshold=MOG2_VARTHRESH, detectShadows=True)

    # The seeding window (rows 0..11) spans source frames 0..(11*step). Warm the
    # subtractor over exactly that span FIRST (spec allows warming on the earliest
    # frames) so a moving target is averaged out of the background and every window
    # row -- including row 0 -- sees a mature model.
    warm_span = SEED_WINDOW * step
    warm_idx = 0
    while warm_idx < warm_span:
        ok, frame = cap.read()
        if not ok:
            break
        proc, _ = resize_long(frame)
        sub.apply(proc)  # default (adaptive) learning rate builds the model
        warm_idx += 1

    # Detect pass: rewind, freeze the model (learningRate=0) and read the target
    # motion at each sampled row against the warmed background.
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    row = 0
    src_idx = 0
    per_row = {}          # row -> list of blobs
    debug_frames = {}     # row -> (bgr, fgmask)
    W = H = frame_area = None
    while row < SEED_WINDOW:
        ok, frame = cap.read()
        if not ok:
            break
        if src_idx % step == 0:
            proc, _ = resize_long(frame)
            if W is None:
                H, W = proc.shape[:2]
                frame_area = float(W * H)
            fg = sub.apply(proc, learningRate=0.0)
            blobs, clean = detect_blobs(fg, frame_area, W, H)
            per_row[row] = blobs
            if want_debug:
                debug_frames[row] = (proc.copy(), clean)
            row += 1
        src_idx += 1
    cap.release()

    # Cluster blobs across rows by centroid proximity -> persistent objects rank
    # above one-off noise.
    clusters = []  # each: {members:[(row,blob)]}
    for r in sorted(per_row):
        for b in per_row[r]:
            # Chain to the cluster whose NEAREST member is within radius, so a
            # translating target links row-to-row even over a long path.
            best = None
            for c in clusters:
                d = min(np.hypot(b["cx"] - m["cx"], b["cy"] - m["cy"])
                        for _, m in c["members"])
                if d <= CLUSTER_RADIUS and (best is None or d < best[1]):
                    best = (c, d)
            if best is None:
                clusters.append({"members": [(r, b)]})
            else:
                best[0]["members"].append((r, b))

    scored = []
    for c in clusters:
        qs = [b["q"] for _, b in c["members"]]
        rows_present = len({r for r, _ in c["members"]})
        cscore = max(qs) + PERSIST_W * min(rows_present - 1, PERSIST_CAP)
        # representative = highest-quality single detection in the cluster
        rep_row, rep_blob = max(c["members"], key=lambda m: m[1]["q"])
        scored.append({"cscore": cscore, "row": rep_row, "box": rep_blob["box"],
                       "rows_present": rows_present, "qmax": max(qs)})
    scored.sort(key=lambda s: s["cscore"], reverse=True)

    # Confidence = cscore normalised to the top cluster (monotonic with rank).
    proposals = []
    if scored:
        top = scored[0]["cscore"]
        for s in scored[:MAX_PROPOSALS]:
            conf = round(s["cscore"] / top, 4) if top > 0 else 0.0
            proposals.append({"row": int(s["row"]), "box": [int(v) for v in s["box"]],
                              "confidence": conf})
    return {"video": video, "proposals": proposals}, per_row, debug_frames


def draw_debug(debug_dir, video, per_row, debug_frames, proposals):
    import os
    os.makedirs(debug_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(video))[0]
    prop_by_row = {}
    for rank, p in enumerate(proposals):
        prop_by_row.setdefault(p["row"], []).append((rank, p))
    for r, (bgr, clean) in debug_frames.items():
        img = bgr.copy()
        # faint all raw blobs (yellow), then final proposals (green, ranked)
        for b in per_row.get(r, []):
            x1, y1, x2, y2 = b["box"]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 200), 1)
        for rank, p in prop_by_row.get(r, []):
            x1, y1, x2, y2 = p["box"]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"#{rank} c={p['confidence']:.2f}", (x1, max(12, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(img, f"row {r}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)
        mask_bgr = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
        combo = np.hstack([img, mask_bgr])
        cv2.imwrite(os.path.join(debug_dir, f"{base}_row{r:02d}.png"), combo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--debug-dir", default=None)
    args = ap.parse_args()

    want_debug = args.debug_dir is not None
    result, per_row, debug_frames = run(args.video, want_debug=want_debug)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    if want_debug:
        draw_debug(args.debug_dir, args.video, per_row, debug_frames, result["proposals"])
        print(f"[debug] overlays -> {args.debug_dir}")


if __name__ == "__main__":
    main()
