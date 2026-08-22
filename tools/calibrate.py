"""Bandwidth (gamma) calibration sweep for the HDC silhouette encoder.

The OnlineHD RF-feature encoder approximates a Gaussian kernel
k(x, y) = exp(-gamma * ||x - y||^2). This script picks gamma empirically by
evaluating, in exact-kernel space, how well three populations separate:

  1. within-cluster pairs   (views bundled into the same memory: must score high)
  2. degraded-true queries  (eroded / blurred / few-pixel true silhouettes:
                             must stay above a workable loose threshold)
  3. distractor queries     (synthetic non-drone shapes: must score low)

It also compares bank granularities (fine = 1 view/memory, through coarse
pose-sector bundles) to test the slides' inclusive/exclusive bank idea
against the writeup's threshold-graded single bank.

Bundled-memory similarity is computed analytically from the Gram matrix:
  sim(q, M) = sum_i k(q, x_i) / sqrt(sum_ij k(x_i, x_j))    for members x_i.

Run:  uv run python calibrate.py
Outputs: calibration/ (plots, cached features, results table)
"""

import csv
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from hdc_det import paths

RENDER_DIR = paths.RENDERS_DIR
OUT_DIR = paths.CALIBRATION_DIR
CANON = 64          # canonical resolution
GAMMAS = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- normalize
def normalize_mask(mask):
    """Binary HxW mask -> canonical CANONxCANON, bbox-cropped,
    aspect-preserved, centered. Returns float32 flat vector, L2-normalized."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    s = CANON / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    im = Image.fromarray((m * 255).astype(np.uint8)).resize((nw, nh),
                                                            Image.BILINEAR)
    canvas = Image.new("L", (CANON, CANON), 0)
    canvas.paste(im, ((CANON - nw) // 2, (CANON - nh) // 2))
    v = (np.asarray(canvas, dtype=np.float32) > 127).astype(np.float32).ravel()
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


def load_alpha(path):
    return np.asarray(Image.open(path).getchannel("A"), dtype=np.uint8) > 127


# ---------------------------------------------------------------- degrade
def degrade(mask, mode):
    """Degrade a binary mask (full-res alpha) the way field conditions would."""
    im = Image.fromarray((mask * 255).astype(np.uint8))
    if mode == "erode":
        im = im.filter(ImageFilter.MinFilter(9))
    elif mode == "blur":
        im = im.filter(ImageFilter.GaussianBlur(6))
    elif mode.startswith("px"):          # few-pixel target: down + back up
        n = int(mode[2:])
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            return mask
        crop = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        s = n / max(crop.size)
        small = crop.resize((max(1, round(crop.size[0] * s)),
                             max(1, round(crop.size[1] * s))), Image.BILINEAR)
        im = small.resize(crop.size, Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8) > 127


DEGRADE_MODES = ["erode", "blur", "px24", "px15", "px10"]


# ---------------------------------------------------------------- distractors
def draw_shape(kind, rng):
    im = Image.new("L", (256, 256), 0)
    d = ImageDraw.Draw(im)
    if kind == "ellipse":
        w, h = rng.integers(40, 220), rng.integers(20, 120)
        d.ellipse((128 - w // 2, 128 - h // 2, 128 + w // 2, 128 + h // 2),
                  fill=255)
    elif kind == "rect":
        w, h = rng.integers(40, 220), rng.integers(15, 120)
        d.rectangle((128 - w // 2, 128 - h // 2, 128 + w // 2, 128 + h // 2),
                    fill=255)
    elif kind == "triangle":  # hard distractor: deltoid-ish
        w, h = rng.integers(80, 220), rng.integers(60, 160)
        d.polygon([(128, 128 - h // 2), (128 - w // 2, 128 + h // 2),
                   (128 + w // 2, 128 + h // 2)], fill=255)
    elif kind == "cross":
        w, t = rng.integers(80, 200), rng.integers(15, 50)
        d.rectangle((128 - w // 2, 128 - t // 2, 128 + w // 2, 128 + t // 2),
                    fill=255)
        d.rectangle((128 - t // 2, 128 - w // 2, 128 + t // 2, 128 + w // 2),
                    fill=255)
    elif kind == "bird":      # body ellipse + two swept wing triangles
        d.ellipse((98, 118, 158, 138), fill=255)
        span, sweep = rng.integers(60, 100), rng.integers(10, 45)
        d.polygon([(128, 122), (128 - span, 128 - sweep), (118, 134)],
                  fill=255)
        d.polygon([(128, 122), (128 + span, 128 - sweep), (138, 134)],
                  fill=255)
    elif kind == "blob":
        noise = rng.random((32, 32))
        im2 = Image.fromarray((noise * 255).astype(np.uint8)).resize(
            (256, 256), Image.BILINEAR).filter(ImageFilter.GaussianBlur(12))
        arr = np.asarray(im2)
        thr = np.quantile(arr, 0.85)
        return arr > thr
    arr = np.asarray(im) > 127
    if kind != "blob":
        # random in-plane rotation, as a field object would appear
        ang = float(rng.uniform(0, 360))
        arr = np.asarray(
            Image.fromarray(arr.astype(np.uint8) * 255).rotate(
                ang, expand=True, fillcolor=0)) > 127
    return arr


DISTRACTOR_KINDS = ["ellipse", "rect", "triangle", "cross", "bird", "blob"]


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cache = os.path.join(OUT_DIR, "features.npz")

    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        X, poses, X_deg, deg_src, deg_mode, X_dis = (
            z["X"], z["poses"], z["X_deg"], z["deg_src"], z["deg_mode"],
            z["X_dis"])
        print(f"loaded cache: {X.shape[0]} views")
    else:
        rows = list(csv.DictReader(open(os.path.join(RENDER_DIR,
                                                     "manifest.csv"))))
        X, poses = [], []
        for i, r in enumerate(rows):
            mask = load_alpha(os.path.join(RENDER_DIR, r["filename"]))
            v = normalize_mask(mask)
            if v is None:
                continue
            X.append(v)
            poses.append((float(r["yaw_deg"]), float(r["pitch_deg"]),
                          float(r["roll_deg"])))
            if (i + 1) % 500 == 0:
                print(f"  views {i + 1}/{len(rows)}")
        X = np.stack(X)
        poses = np.array(poses)

        # degraded-true: sample views, degrade at full res, renormalize
        idx = RNG.choice(len(X), 250, replace=False)
        X_deg, deg_src, deg_mode = [], [], []
        for j, i in enumerate(idx):
            mask = load_alpha(os.path.join(RENDER_DIR,
                                           rows[int(i)]["filename"]))
            for mode in DEGRADE_MODES:
                v = normalize_mask(degrade(mask, mode))
                if v is not None:
                    X_deg.append(v)
                    deg_src.append(i)
                    deg_mode.append(mode)
            if (j + 1) % 50 == 0:
                print(f"  degraded {j + 1}/{len(idx)}")
        X_deg, deg_src = np.stack(X_deg), np.array(deg_src)
        deg_mode = np.array(deg_mode)

        # distractors
        X_dis = []
        for kind in DISTRACTOR_KINDS:
            for _ in range(60):
                v = normalize_mask(draw_shape(kind, RNG))
                if v is not None:
                    X_dis.append(v)
        X_dis = np.stack(X_dis)
        np.savez_compressed(cache, X=X, poses=poses, X_deg=X_deg,
                            deg_src=deg_src, deg_mode=deg_mode, X_dis=X_dis)
        print(f"features cached: {X.shape[0]} views, {X_deg.shape[0]} "
              f"degraded, {X_dis.shape[0]} distractors")

    n = len(X)

    # squared distances (rows are L2-normalized: d2 = 2 - 2 G)
    def d2(A, B):
        return np.clip(2.0 - 2.0 * (A @ B.T), 0, None)

    D2_vv = d2(X, X)
    D2_dg = d2(X_deg, X)
    D2_ds = d2(X_dis, X)

    # angular separation (geodesic) for sampled view pairs
    def rotmats(p):
        pi, rl, yw = np.radians(p[:, 1]), np.radians(p[:, 2]), np.radians(
            p[:, 0])
        cx, sx = np.cos(pi), np.sin(pi)
        cy, sy = np.cos(rl), np.sin(rl)
        cz, sz = np.cos(yw), np.sin(yw)
        Rx = np.stack([np.ones_like(cx), 0 * cx, 0 * cx, 0 * cx, cx, -sx,
                       0 * cx, sx, cx], -1).reshape(-1, 3, 3)
        Ry = np.stack([cy, 0 * cy, sy, 0 * cy, np.ones_like(cy), 0 * cy, -sy,
                       0 * cy, cy], -1).reshape(-1, 3, 3)
        Rz = np.stack([cz, -sz, 0 * cz, sz, cz, 0 * cz, 0 * cz, 0 * cz,
                       np.ones_like(cz)], -1).reshape(-1, 3, 3)
        return Rz @ Ry @ Rx     # Blender XYZ euler: X applied first

    R = rotmats(poses)
    pi_idx = RNG.integers(0, n, 200_000)
    pj_idx = RNG.integers(0, n, 200_000)
    keep = pi_idx != pj_idx
    pi_idx, pj_idx = pi_idx[keep], pj_idx[keep]
    tr = np.einsum("nij,nij->n", R[pi_idx], R[pj_idx])
    ang = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
    pair_d2 = D2_vv[pi_idx, pj_idx]

    # pose-sector bank granularities: bundle cells of the 15/15/30 grid
    def sector_clusters(cell_yaw, cell_pitch, cell_roll):
        key = (np.floor(poses[:, 0] / cell_yaw).astype(int) * 10_000
               + np.floor((poses[:, 1] + 90) / cell_pitch).astype(int) * 100
               + np.floor(poses[:, 2] / cell_roll).astype(int))
        _, labels = np.unique(key, return_inverse=True)
        return labels

    granularities = {
        "fine (1 view/mem, n=3744)": np.arange(n),
        "medium (30deg cells)": sector_clusters(30, 30, 60),
        "coarse (60deg cells)": sector_clusters(60, 60, 120),
        "inclusive (90deg cells)": sector_clusters(90, 90, 360),
    }

    def bank_scores(K_q, K_vv, labels):
        """Closed-form similarity of queries to bundled memories; max/query."""
        m = labels.max() + 1
        onehot = np.zeros((n, m), dtype=np.float32)
        onehot[np.arange(n), labels] = 1.0
        num = K_q @ onehot                                  # (q, m)
        denom = np.sqrt(np.einsum("im,ij,jm->m", onehot, K_vv, onehot))
        return (num / denom).max(axis=1)

    # sweep
    results = []
    print("\ngamma sweep (exact kernel):")
    hdr = (f"{'gamma':>6} | {'neighbor<=20deg':>15} | {'degraded':>22} | "
           f"{'distractor':>10} | {'AUC fine':>8} | {'AUC incl':>8}")
    print(hdr)
    print("-" * len(hdr))
    curves = {}
    for g in GAMMAS:
        K_vv = np.exp(-g * D2_vv).astype(np.float32)
        K_dg = np.exp(-g * D2_dg).astype(np.float32)
        K_ds = np.exp(-g * D2_ds).astype(np.float32)

        neigh = np.exp(-g * pair_d2[ang <= 20])
        scores = {}
        for name, labels in granularities.items():
            s_deg = bank_scores(K_dg, K_vv, labels)
            s_dis = bank_scores(K_ds, K_vv, labels)
            y = np.r_[np.ones(len(s_deg)), np.zeros(len(s_dis))]
            s = np.r_[s_deg, s_dis]
            order = np.argsort(s)
            ranks = np.empty(len(s))
            ranks[order] = np.arange(1, len(s) + 1)
            n1, n0 = len(s_deg), len(s_dis)
            auc = (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
            scores[name] = (s_deg, s_dis, auc)

        f_deg, f_dis, f_auc = scores["fine (1 view/mem, n=3744)"]
        _, _, i_auc = scores["inclusive (90deg cells)"]
        results.append((g, scores))
        curves[g] = (ang, np.exp(-g * pair_d2))
        print(f"{g:>6} | med {np.median(neigh):.3f}        | "
              f"med {np.median(f_deg):.3f} p05 {np.quantile(f_deg, .05):.3f} | "
              f"p95 {np.quantile(f_dis, .95):.3f} | {f_auc:8.4f} | "
              f"{i_auc:8.4f}")

    # ---- plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. similarity vs angular separation
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.arange(0, 185, 5)
    for g in GAMMAS:
        a, k = curves[g]
        med = [np.median(k[(a >= lo) & (a < lo + 5)]) for lo in bins[:-1]]
        ax.plot(bins[:-1] + 2.5, med, label=f"gamma={g}")
    ax.set_xlabel("angular separation between views (deg)")
    ax.set_ylabel("kernel similarity (median)")
    ax.set_title("Similarity vs pose separation")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "sim_vs_angle.png"), dpi=130)

    # 2. population histograms per gamma (fine bank)
    fig, axes = plt.subplots(2, 4, figsize=(18, 7), sharex=True)
    for axn, (g, scores) in zip(axes.ravel(), results):
        s_deg, s_dis, auc = scores["fine (1 view/mem, n=3744)"]
        a, k = curves[g]
        axn.hist(k[a <= 20], bins=50, alpha=0.5, density=True,
                 label="neighbor views (<=20deg)")
        axn.hist(s_deg, bins=50, alpha=0.5, density=True,
                 label="degraded-true (max vs bank)")
        axn.hist(s_dis, bins=50, alpha=0.5, density=True,
                 label="distractor (max vs bank)")
        axn.set_title(f"gamma={g}  AUC={auc:.4f}")
    axes[0, 0].legend(fontsize=7)
    for axn in axes[1]:
        axn.set_xlabel("similarity")
    fig.suptitle("Population separation, fine bank (exact kernel)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "populations.png"), dpi=130)

    # 3. granularity comparison at each gamma (AUC)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in granularities:
        ax.plot(GAMMAS, [dict(r[1].items())[name][2] for r in results],
                marker="o", label=name)
    ax.set_xscale("log")
    ax.set_xlabel("gamma")
    ax.set_ylabel("AUC (degraded-true vs distractor)")
    ax.set_title("Bank granularity comparison")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "granularity_auc.png"), dpi=130)

    # 4. degradation-mode breakdown at best gamma
    best_g, best_scores = max(
        results, key=lambda r: r[1]["fine (1 view/mem, n=3744)"][2])
    K_dg = np.exp(-best_g * D2_dg).astype(np.float32)
    K_vv = np.exp(-best_g * D2_vv).astype(np.float32)
    s_deg = bank_scores(K_dg, K_vv, np.arange(n))
    fig, ax = plt.subplots(figsize=(8, 5))
    data = [s_deg[deg_mode == m] for m in DEGRADE_MODES]
    ax.boxplot(data, tick_labels=DEGRADE_MODES)
    ax.set_ylabel("max similarity vs fine bank")
    ax.set_title(f"Degradation-mode breakdown (gamma={best_g})")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "degradation_modes.png"), dpi=130)

    print(f"\nbest gamma (fine-bank AUC): {best_g}")
    print(f"plots written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
