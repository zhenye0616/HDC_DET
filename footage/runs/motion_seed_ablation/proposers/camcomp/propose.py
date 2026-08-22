#!/usr/bin/env python3
"""Camera-motion-compensated seed-box proposer (classical CV only).

Given a video, propose up to 3 candidate seed boxes likely to contain a small
independently-moving flying object. The key idea: the camera may pan/follow, so
plain frame differencing lights up the whole background. Instead we estimate the
dominant (camera / background-plane) motion between consecutive sampled frames
via sparse LK optical flow + RANSAC homography, warp the previous frame onto the
current one, and only THEN difference. Residual = motion the camera model could
not explain = independently moving objects.

Sampling contract (must match the downstream evaluator exactly):
    native fps -> step = max(1, round(native/6)); keep source frames idx%step==0
    resize each kept frame so its LONG side <= 1024 (INTER_AREA).
All output coordinates are pixels in this sampled+resized frame space.

Usage:
    python propose.py --video <path> --out <proposals.json> [--debug-dir <dir>]
"""

import argparse
import json
import os

import cv2
import numpy as np

# ---- Sampling contract (hardcoded per task) --------------------------------
TARGET_FPS = 6.0
MAX_LONG_SIDE = 1024
SEED_WINDOW = 12  # proposals must land in sampled rows 0..11

# ---- One parameter set for ALL clips (no per-clip tuning) -------------------
# Camera-model estimation
MIN_TRACK_PTS = 12         # below this, assume static camera (identity warp)
GFTT_MAX = 800             # candidate background features per frame
GFTT_QUALITY = 0.01
GFTT_MIN_DIST = 8
RANSAC_REPROJ = 3.0

# Residual differencing -> blobs
DIFF_BLUR = 3              # gaussian blur on frames before diff (kill sensor noise)
THRESH_K = 4.0            # residual threshold = mean + K*std of the diff image
THRESH_FLOOR = 12         # absolute floor on the threshold (0-255)
OPEN_KSZ = 3              # morphological open (speckle removal)
CLOSE_KSZ = 5            # morphological close (join a fragmented object)
BORDER_FRAC = 0.02        # ignore residual within this frac of the frame border

# Blob acceptance (fractions of frame area / size, so resolution-independent)
MIN_AREA_FRAC = 3e-5      # ~10px @ 1024x576; distant drone is a few px
MAX_AREA_FRAC = 6e-2      # reject huge blobs = background misregistration
MIN_FILL = 0.18          # area / bbox_area; parallax edges are thin -> low fill
MAX_ASPECT = 6.0         # reject long thin streaks (mis-warped edges)

# Track linking across rows
LINK_DIST_FRAC = 0.10    # max centroid jump between rows (frac of frame diagonal)

# Output box margin
BOX_MARGIN_FRAC = 0.18   # expand the tight bbox by this fraction each side
BOX_MARGIN_MIN = 4       # ... but at least this many pixels


def load_sampled_frames(video, max_rows=None):
    """Return list of BGR frames per the sampling contract."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(native / TARGET_FPS))
    frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            h, w = frame.shape[:2]
            scale = MAX_LONG_SIDE / max(h, w)
            if scale < 1.0:
                frame = cv2.resize(frame, (round(w * scale), round(h * scale)),
                                   interpolation=cv2.INTER_AREA)
            frames.append(frame)
            if max_rows is not None and len(frames) >= max_rows:
                break
        idx += 1
    cap.release()
    return frames


def estimate_camera_warp(prev_gray, cur_gray):
    """Estimate homography mapping prev->cur from background features.

    Returns (H or None, n_inliers). None means fall back to identity (e.g. a
    sky scene with too few trackable features -> camera is effectively static).
    """
    pts0 = cv2.goodFeaturesToTrack(prev_gray, GFTT_MAX, GFTT_QUALITY,
                                   GFTT_MIN_DIST)
    if pts0 is None or len(pts0) < MIN_TRACK_PTS:
        return None, 0
    pts1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, pts0, None)
    if pts1 is None:
        return None, 0
    st = st.reshape(-1).astype(bool)
    p0 = pts0.reshape(-1, 2)[st]
    p1 = pts1.reshape(-1, 2)[st]
    if len(p0) < MIN_TRACK_PTS:
        return None, 0
    H, mask = cv2.findHomography(p0, p1, cv2.RANSAC, RANSAC_REPROJ)
    if H is None:
        return None, 0
    return H, int(mask.sum()) if mask is not None else 0


def _warp_diff(src_gray, cur_gray):
    """Camera-compensate src onto cur, return blurred abs-diff (uint8)."""
    h, w = cur_gray.shape[:2]
    H, _ = estimate_camera_warp(src_gray, cur_gray)
    if H is not None:
        warped = cv2.warpPerspective(src_gray, H, (w, h),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT)
    else:
        warped = src_gray
    a = cv2.GaussianBlur(warped, (0, 0), DIFF_BLUR)
    b = cv2.GaussianBlur(cur_gray, (0, 0), DIFF_BLUR)
    return cv2.absdiff(a, b)


def residual_blobs(prev_bgr, cur_bgr, next_bgr):
    """Three-frame camera-compensated diff -> candidate blobs at the CURRENT pos.

    diff(prev->cur) lights up the object at both its old and new positions;
    diff(cur<-next) does the same. Their per-pixel minimum keeps only the
    CURRENT-frame position (object is 'new' in the first, 'old' in the second),
    canceling the trailing ghost and any flicker that isn't coherent in both.
    """
    h, w = cur_bgr.shape[:2]
    prev_gray = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    cur_gray = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)
    next_gray = cv2.cvtColor(next_bgr, cv2.COLOR_BGR2GRAY)

    d1 = _warp_diff(prev_gray, cur_gray)
    d2 = _warp_diff(next_gray, cur_gray)
    diff = cv2.min(d1, d2)  # AND-like: strong only at the current object position

    # Blank out the border: warping leaves a mismatched frame edge.
    bx, by = int(w * BORDER_FRAC) + 2, int(h * BORDER_FRAC) + 2
    diff[:by, :] = 0
    diff[-by:, :] = 0
    diff[:, :bx] = 0
    diff[:, -bx:] = 0

    thr = max(THRESH_FLOOR, diff.mean() + THRESH_K * diff.std())
    _, mask = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)

    if OPEN_KSZ > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KSZ, OPEN_KSZ))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    if CLOSE_KSZ > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_KSZ, CLOSE_KSZ))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    frame_area = float(h * w)
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blobs = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        area_frac = area / frame_area
        if area_frac < MIN_AREA_FRAC or area_frac > MAX_AREA_FRAC:
            continue
        fill = area / float(bw * bh)
        if fill < MIN_FILL:
            continue
        aspect = max(bw, bh) / max(1.0, min(bw, bh))
        if aspect > MAX_ASPECT:
            continue
        cx, cy = cents[i]
        # mean residual intensity inside the blob's bbox (evidence strength)
        roi = diff[y:y + bh, x:x + bw]
        strength = float(roi.mean())
        blobs.append({
            "cx": float(cx), "cy": float(cy),
            "x": int(x), "y": int(y), "w": int(bw), "h": int(bh),
            "area": int(area), "fill": float(fill),
            "aspect": float(aspect), "strength": strength,
        })
    return blobs


def blob_score(blob, frame_area):
    """Per-blob desirability: compact, small-but-not-noise, strong residual."""
    area_frac = blob["area"] / frame_area
    # size prior: broad log-gaussian spanning tiny distant targets (a few px) up
    # to a near-camera drone (a few % of frame). Kept wide so it discriminates
    # only against noise-scale and background-scale blobs, not target size.
    target = 2.0e-3
    s_size = np.exp(-0.5 * (np.log(area_frac / target) / 2.0) ** 2)
    s_fill = blob["fill"]
    s_strength = min(1.0, blob["strength"] / 60.0)
    s_aspect = 1.0 / (1.0 + 0.3 * (blob["aspect"] - 1.0))
    # Compactness matters: a drone is a solid convex blob (high fill); parallax
    # residual on terrain/building edges is fragmented/edge-following (low fill).
    return float(s_size * (0.2 + 0.8 * s_fill) * (0.3 + 0.7 * s_strength) * s_aspect)


def link_tracks(per_row_blobs, diag, frame_area):
    """Greedy nearest-neighbour linking of blobs across consecutive rows.

    Returns tracks: list of dicts with member blobs (each tagged with its row).
    A track that persists across rows = a real moving object, not a one-off
    parallax flicker.
    """
    link_dist = LINK_DIST_FRAC * diag
    tracks = []  # each: {"members":[(row,blob)], "last_row", "last_c"}
    for row, blobs in per_row_blobs:
        for b in blobs:
            b["_score"] = blob_score(b, frame_area)
        used = set()
        # extend existing tracks
        for tr in tracks:
            if row - tr["last_row"] > 1:
                continue
            best, bd = None, link_dist
            for j, b in enumerate(blobs):
                if j in used:
                    continue
                d = np.hypot(b["cx"] - tr["last_c"][0], b["cy"] - tr["last_c"][1])
                if d < bd:
                    bd, best = d, j
            if best is not None:
                b = blobs[best]
                tr["members"].append((row, b))
                tr["last_row"] = row
                tr["last_c"] = (b["cx"], b["cy"])
                used.add(best)
        # start new tracks for unmatched blobs
        for j, b in enumerate(blobs):
            if j in used:
                continue
            tracks.append({"members": [(row, b)], "last_row": row,
                           "last_c": (b["cx"], b["cy"])})
    return tracks


def track_displacement(tr):
    """Max centroid excursion across the track (pixels)."""
    cs = [(b["cx"], b["cy"]) for _, b in tr["members"]]
    if len(cs) < 2:
        return 0.0
    return float(max(np.hypot(a[0] - b[0], a[1] - b[1])
                     for a in cs for b in cs))


def track_score(tr, diag):
    """Aggregate track quality: evidence * persistence * moves-on-screen.

    A flying object translates across the frame; a screen-fixed HUD element,
    watermark, or minimap sits at a constant pixel (near-zero displacement) yet
    can persist for many rows. The displacement factor demotes those static
    distractors without hand-marking any image region.
    """
    scores = [b["_score"] for _, b in tr["members"]]
    length = len(tr["members"])
    # Reward persistence, but SATURATE: a genuine target is confirmed by a few
    # consistent frames. Without a cap, a persistent background artifact (an
    # uncompensated foreground building under a following camera) would win on
    # longevity alone over a solid, compact, but shorter-lived target track.
    length_bonus = 1.0 + 0.5 * (min(length, 5) - 1)
    disp = track_displacement(tr) / diag      # fraction of frame diagonal
    move = 0.35 + 0.65 * (1.0 - np.exp(-disp / 0.01))  # ->0.35 static, ->1 moving
    return float(np.mean(scores) * length_bonus * move)


def best_member_in_window(tr):
    """Pick the strongest member blob that lands in the seed window rows."""
    cand = [(r, b) for r, b in tr["members"] if r < SEED_WINDOW]
    if not cand:
        return None
    return max(cand, key=lambda rb: rb[1]["_score"])


def make_box(blob, w, h):
    mx = max(BOX_MARGIN_MIN, int(round(blob["w"] * BOX_MARGIN_FRAC)))
    my = max(BOX_MARGIN_MIN, int(round(blob["h"] * BOX_MARGIN_FRAC)))
    x1 = max(0, blob["x"] - mx)
    y1 = max(0, blob["y"] - my)
    x2 = min(w, blob["x"] + blob["w"] + mx)
    y2 = min(h, blob["y"] + blob["h"] + my)
    return [int(x1), int(y1), int(x2), int(y2)]


def propose(video, debug_dir=None):
    # three-frame diff needs row+1; to keep middle-rows up to SEED_WINDOW-1 (=11)
    # available as a middle frame we load through row SEED_WINDOW (+1 neighbour).
    frames = load_sampled_frames(video, max_rows=SEED_WINDOW + 2)
    if len(frames) < 2:
        return {"video": video, "proposals": []}
    h, w = frames[0].shape[:2]
    diag = np.hypot(w, h)
    frame_area = float(h * w)

    per_row_blobs = []
    for row in range(1, len(frames) - 1):
        blobs = residual_blobs(frames[row - 1], frames[row], frames[row + 1])
        # membership row = the middle/current frame (where the object now sits)
        per_row_blobs.append((row, blobs))

    tracks = link_tracks(per_row_blobs, diag, frame_area)

    ranked = sorted(tracks, key=lambda tr: track_score(tr, diag), reverse=True)

    if os.environ.get("DUMP_TRACKS"):
        for tr in ranked[:10]:
            rows = [r for r, _ in tr["members"]]
            c = tr["members"][-1][1]
            print(f"  len={len(tr['members'])} rows={rows} "
                  f"disp={track_displacement(tr):.0f} "
                  f"score={track_score(tr, diag):.3f} "
                  f"lastc=({c['cx']:.0f},{c['cy']:.0f}) fill={c['fill']:.2f}")
    proposals = []
    chosen_centroids = []
    for tr in ranked:
        pick = best_member_in_window(tr)
        if pick is None:
            continue
        row, blob = pick
        # spatial dedupe: skip a track whose pick overlaps an accepted one
        c = (blob["cx"], blob["cy"])
        if any(np.hypot(c[0] - pc[0], c[1] - pc[1]) < 0.06 * diag
               for pc in chosen_centroids):
            continue
        box = make_box(blob, w, h)
        conf = round(min(0.99, track_score(tr, diag)), 4)
        proposals.append({"row": int(row), "box": box, "confidence": conf})
        chosen_centroids.append(c)
        if len(proposals) >= 3:
            break

    if debug_dir:
        _dump_debug(frames, proposals, debug_dir, video)

    return {"video": video, "proposals": proposals}


def _dump_debug(frames, proposals, debug_dir, video):
    os.makedirs(debug_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(video))[0]
    colors = [(0, 0, 255), (0, 200, 255), (0, 255, 0)]
    by_row = {}
    for rank, p in enumerate(proposals):
        by_row.setdefault(p["row"], []).append((rank, p))
    for row, items in by_row.items():
        if row >= len(frames):
            continue
        img = frames[row].copy()
        for rank, p in items:
            x1, y1, x2, y2 = p["box"]
            col = colors[min(rank, 2)]
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            cv2.putText(img, f"#{rank+1} {p['confidence']:.2f}",
                        (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, col, 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(debug_dir, f"{base}_row{row:02d}.png"), img)
    # also dump an "all boxes on their rows" contact sheet is overkill; done.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--debug-dir", default=None)
    args = ap.parse_args()
    result = propose(args.video, debug_dir=args.debug_dir)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
