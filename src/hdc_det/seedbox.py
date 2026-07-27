"""Camera-motion-compensated auto-seeder for the SAM2 video predictor.

Promoted verbatim from the winning proposer of the 2026-07-12 motion-seed
ablation (footage/runs/motion_seed_ablation/ — "camcomp"; the archived
original is proposers/camcomp/propose.py). Given the pipeline's already
sampled frames, it proposes up to 3 candidate seed boxes likely to contain a
small independently-moving flying object; the rank-1 proposal seeds
pipeline.segment_and_match when the operator supplies no manual box.

The key idea: the camera may pan/follow, so plain frame differencing lights
up the whole background. Instead estimate the dominant (camera /
background-plane) motion between consecutive sampled frames via sparse LK
optical flow + RANSAC homography, warp the neighbour frame onto the current
one, and only THEN difference. Residual = motion the camera model could not
explain = independently moving objects. Classical CV only — the HDC bank
stays the only identification decision-maker.

Ablation-established caveats:
- Works on static cameras and follow cameras over ~planar backgrounds;
  heavy near-field parallax (off-plane foreground clutter) can out-rank the
  target — motion alone cannot fix that regime.
- Every wrong-seed false positive observed in the ablation scored below
  0.60, so HDC_LOOSE=0.60 is the measured safe floor when auto-seeding
  cluttered scenes (defaults stay 0.70/0.50).
"""
import cv2
import numpy as np

SEED_WINDOW = 12   # proposals must land in sampled rows 0..11
# rows needed by the three-frame diff for every candidate middle row
SEED_SCAN_ROWS = SEED_WINDOW + 2

# ---- One parameter set for ALL clips (no per-clip tuning) -------------------
# Camera-model estimation
MIN_TRACK_PTS = 12         # below this, assume static camera (identity warp)
GFTT_MAX = 800             # candidate background features per frame
GFTT_QUALITY = 0.01
GFTT_MIN_DIST = 8
RANSAC_REPROJ = 3.0

# Residual differencing -> blobs
DIFF_BLUR = 3              # gaussian blur on frames before diff (sensor noise)
THRESH_K = 4.0             # residual threshold = mean + K*std of the diff image
THRESH_FLOOR = 12          # absolute floor on the threshold (0-255)
OPEN_KSZ = 3               # morphological open (speckle removal)
CLOSE_KSZ = 5              # morphological close (join a fragmented object)
BORDER_FRAC = 0.02         # ignore residual within this frac of the border

# Blob acceptance (fractions of frame area / size, resolution-independent)
MIN_AREA_FRAC = 3e-5       # ~10px @ 1024x576; distant drone is a few px
MAX_AREA_FRAC = 6e-2       # reject huge blobs = background misregistration
MIN_FILL = 0.18            # area / bbox_area; parallax edges are thin
MAX_ASPECT = 6.0           # reject long thin streaks (mis-warped edges)

# Track linking across rows
LINK_DIST_FRAC = 0.10      # max centroid jump between rows (frac of diagonal)

# Output box margin
BOX_MARGIN_FRAC = 0.18     # expand the tight bbox by this fraction each side
BOX_MARGIN_MIN = 4         # ... but at least this many pixels


def _estimate_camera_warp(prev_gray, cur_gray):
    """Estimate homography mapping prev->cur from background features.

    Returns (H or None, n_inliers). None means fall back to identity (e.g. a
    sky scene with too few trackable features -> camera effectively static).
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
    H, _ = _estimate_camera_warp(src_gray, cur_gray)
    if H is not None:
        warped = cv2.warpPerspective(src_gray, H, (w, h),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT)
    else:
        warped = src_gray
    a = cv2.GaussianBlur(warped, (0, 0), DIFF_BLUR)
    b = cv2.GaussianBlur(cur_gray, (0, 0), DIFF_BLUR)
    return cv2.absdiff(a, b)


def _residual_blobs(prev_gray, cur_gray, next_gray):
    """Three-frame camera-compensated diff -> candidate blobs at the CURRENT
    position.

    diff(prev->cur) lights the object at both its old and new positions;
    diff(next->cur) does the same. Their per-pixel minimum keeps only the
    CURRENT-frame position, canceling the trailing ghost and any flicker that
    is not coherent in both.
    """
    h, w = cur_gray.shape[:2]
    d1 = _warp_diff(prev_gray, cur_gray)
    d2 = _warp_diff(next_gray, cur_gray)
    diff = cv2.min(d1, d2)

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
        blobs.append({
            "cx": float(cx), "cy": float(cy),
            "x": int(x), "y": int(y), "w": int(bw), "h": int(bh),
            "area": int(area), "fill": float(fill),
            "aspect": float(aspect), "strength": float(roi.mean()),
        })
    return blobs


def _blob_score(blob, frame_area):
    """Per-blob desirability: compact, small-but-not-noise, strong residual."""
    area_frac = blob["area"] / frame_area
    # size prior: broad log-gaussian spanning tiny distant targets up to a
    # near-camera drone; discriminates only against noise- and
    # background-scale blobs, not target size.
    target = 2.0e-3
    s_size = np.exp(-0.5 * (np.log(area_frac / target) / 2.0) ** 2)
    s_fill = blob["fill"]
    s_strength = min(1.0, blob["strength"] / 60.0)
    s_aspect = 1.0 / (1.0 + 0.3 * (blob["aspect"] - 1.0))
    # Compactness matters: a drone is a solid convex blob (high fill);
    # parallax residual on terrain/building edges is fragmented (low fill).
    return float(s_size * (0.2 + 0.8 * s_fill)
                 * (0.3 + 0.7 * s_strength) * s_aspect)


def _link_tracks(per_row_blobs, diag, frame_area):
    """Greedy nearest-neighbour linking of blobs across consecutive rows.

    A track that persists across rows = a real moving object, not a one-off
    parallax flicker.
    """
    link_dist = LINK_DIST_FRAC * diag
    tracks = []  # each: {"members": [(row, blob)], "last_row", "last_c"}
    for row, blobs in per_row_blobs:
        for b in blobs:
            b["_score"] = _blob_score(b, frame_area)
        used = set()
        for tr in tracks:
            if row - tr["last_row"] > 1:
                continue
            best, bd = None, link_dist
            for j, b in enumerate(blobs):
                if j in used:
                    continue
                d = np.hypot(b["cx"] - tr["last_c"][0],
                             b["cy"] - tr["last_c"][1])
                if d < bd:
                    bd, best = d, j
            if best is not None:
                b = blobs[best]
                tr["members"].append((row, b))
                tr["last_row"] = row
                tr["last_c"] = (b["cx"], b["cy"])
                used.add(best)
        for j, b in enumerate(blobs):
            if j in used:
                continue
            tracks.append({"members": [(row, b)], "last_row": row,
                           "last_c": (b["cx"], b["cy"])})
    return tracks


def _track_displacement(tr):
    """Max centroid excursion across the track (pixels)."""
    cs = [(b["cx"], b["cy"]) for _, b in tr["members"]]
    if len(cs) < 2:
        return 0.0
    return float(max(np.hypot(a[0] - b[0], a[1] - b[1])
                     for a in cs for b in cs))


def _track_score(tr, diag):
    """Aggregate track quality: evidence * persistence * moves-on-screen.

    A flying object translates across the frame; a screen-fixed HUD element
    or watermark sits at a constant pixel yet can persist for many rows —
    the displacement factor demotes those. The persistence bonus SATURATES
    (~5 frames) so a persistent uncompensated background artifact cannot win
    on longevity alone.
    """
    scores = [b["_score"] for _, b in tr["members"]]
    length_bonus = 1.0 + 0.5 * (min(len(tr["members"]), 5) - 1)
    disp = _track_displacement(tr) / diag
    move = 0.35 + 0.65 * (1.0 - np.exp(-disp / 0.01))
    return float(np.mean(scores) * length_bonus * move)


def _best_member_in_window(tr):
    cand = [(r, b) for r, b in tr["members"] if r < SEED_WINDOW]
    if not cand:
        return None
    return max(cand, key=lambda rb: rb[1]["_score"])


def _make_box(blob, w, h):
    mx = max(BOX_MARGIN_MIN, int(round(blob["w"] * BOX_MARGIN_FRAC)))
    my = max(BOX_MARGIN_MIN, int(round(blob["h"] * BOX_MARGIN_FRAC)))
    return [int(max(0, blob["x"] - mx)),
            int(max(0, blob["y"] - my)),
            int(min(w, blob["x"] + blob["w"] + mx)),
            int(min(h, blob["y"] + blob["h"] + my))]


def propose_seed_box(frames):
    """Propose up to 3 seed boxes from the pipeline's sampled frames.

    frames: list of (source_index, rgb_uint8_HxWx3) — the same rows that will
    be handed to pipeline.segment_and_match, so the returned ``row`` is
    directly usable as its ``seed_frame`` and ``box`` as its ``seed_box``.
    Only the first SEED_SCAN_ROWS frames are examined.

    Returns a ranked list of {"row": int, "box": [x1, y1, x2, y2],
    "confidence": float}; empty when no candidate survives (featureless or
    too-short input).
    """
    scan = frames[:SEED_SCAN_ROWS]
    if len(scan) < 3:
        return []
    h, w = scan[0][1].shape[:2]
    diag = float(np.hypot(w, h))
    frame_area = float(h * w)

    grays = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for _, rgb in scan]
    per_row_blobs = []
    for row in range(1, len(grays) - 1):
        per_row_blobs.append(
            (row, _residual_blobs(grays[row - 1], grays[row], grays[row + 1])))

    tracks = _link_tracks(per_row_blobs, diag, frame_area)
    ranked = sorted(tracks, key=lambda tr: _track_score(tr, diag),
                    reverse=True)

    proposals = []
    chosen_centroids = []
    for tr in ranked:
        pick = _best_member_in_window(tr)
        if pick is None:
            continue
        row, blob = pick
        c = (blob["cx"], blob["cy"])
        # spatial dedupe: skip a track whose pick overlaps an accepted one
        if any(np.hypot(c[0] - pc[0], c[1] - pc[1]) < 0.06 * diag
               for pc in chosen_centroids):
            continue
        proposals.append({"row": int(row), "box": _make_box(blob, w, h),
                          "confidence": round(min(0.99, _track_score(tr, diag)), 4)})
        chosen_centroids.append(c)
        if len(proposals) >= 3:
            break
    return proposals
