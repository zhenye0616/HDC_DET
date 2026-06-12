"""Build pre-verified demo scenes for the Gradio gallery.

Composites rendered drone views (renders/ + manifest.csv) onto procedural
sky backgrounds, adds procedural bird distractors, writes
demo_scenes/<name>.png + demo_scenes/scenes.json, then verifies every
scene through the real runtime path (SAM -> normalize_mask -> bank.npz)
and exits non-zero if any scene misses its expected verdict band.

Run:  uv run python make_demo_scenes.py [--out demo_scenes] [--only NAME]
          [--backgrounds DIR] [--device mps|cpu]

SAM/torch are imported only inside verification, so the pure helpers stay
unit-testable without loading models.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 1280, 720
FOG_COLOR = np.float32([205, 206, 210])


def _noise(w, h, rng, scale):
    """Low-frequency noise in [0,1]: small random grid upscaled bilinearly."""
    small = rng.random((max(2, h // scale), max(2, w // scale)))
    img = Image.fromarray((small * 255).astype(np.uint8))
    return np.asarray(img.resize((w, h), Image.BILINEAR),
                      dtype=np.float32) / 255.0


def sky_clear(w, h, rng):
    """Blue vertical gradient + faint noise. Returns (h, w, 3) uint8."""
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    r = np.broadcast_to(100 + 80 * t, (h, w))
    g = np.broadcast_to(150 + 60 * t, (h, w))
    b = np.broadcast_to(220 + 25 * t, (h, w))
    base = np.stack([r, g, b], axis=-1).astype(np.float32)
    base += (_noise(w, h, rng, 16)[..., None] - 0.5) * 6
    return np.clip(base, 0, 255).astype(np.uint8)


def sky_overcast(w, h, rng):
    """Gray gradient + blurred low-frequency noise (test_frame.png style)."""
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    lum = 185 - 30 * t + (_noise(w, h, rng, 8) - 0.5) * 30
    arr = np.stack([lum + 2, lum + 3, lum + 8], axis=-1)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return np.asarray(img.filter(ImageFilter.GaussianBlur(6)))


def apply_fog(arr, strength):
    """Blend frame toward fog gray and soften. strength in [0, 1]."""
    out = arr.astype(np.float32) * (1 - strength) + FOG_COLOR * strength
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    return np.asarray(img.filter(ImageFilter.GaussianBlur(2)))


def load_manifest(renders_dir="renders"):
    """manifest.csv -> {(yaw, pitch, roll) int tuple: filename}."""
    table = {}
    with open(os.path.join(renders_dir, "manifest.csv")) as f:
        for row in csv.DictReader(f):
            key = (int(float(row["yaw_deg"])), int(float(row["pitch_deg"])),
                   int(float(row["roll_deg"])))
            table[key] = row["filename"]
    return table


def composite_drone(bg_img, render_rgba, center, width_px, fog=0.0):
    """Paste a rendered RGBA view onto bg_img (PIL RGB, in place), scaled
    so the drone's tight bbox is width_px wide. Blends toward fog gray when
    fog > 0 and softens edges. Returns the pasted tight bbox (x, y, w, h)."""
    render_rgba = render_rgba.convert("RGBA")
    rgba = np.asarray(render_rgba)
    ys, xs = np.nonzero(rgba[..., 3] > 8)
    crop = render_rgba.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    s = width_px / crop.width
    nw, nh = max(1, round(crop.width * s)), max(1, round(crop.height * s))
    crop = crop.resize((nw, nh), Image.LANCZOS)
    arr = np.asarray(crop).astype(np.float32)
    if fog > 0:
        arr[..., :3] = arr[..., :3] * (1 - fog) + FOG_COLOR * fog
        arr[..., 3] *= (1 - 0.35 * fog)      # fade silhouette into murk
    crop = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    crop = crop.filter(ImageFilter.GaussianBlur(0.6))
    x, y = int(center[0] - nw / 2), int(center[1] - nh / 2)
    bg_img.paste(crop, (x, y), crop)
    return (x, y, nw, nh)


def draw_birds(img, rng, n, region):
    """Tiny dark gull arcs (test_frame.png style). region=(x0, y0, x1, y1).
    Returns list of (x, y, w, h) boxes."""
    d = ImageDraw.Draw(img)
    boxes = []
    for _ in range(n):
        cx = int(rng.integers(region[0], region[2]))
        cy = int(rng.integers(region[1], region[3]))
        w = int(rng.integers(10, 18))
        h = max(3, w // 3)
        shade = 40 + int(rng.integers(0, 30))
        col = (shade, shade, shade)
        d.arc([cx - w // 2, cy - h, cx, cy + h], 180, 360, fill=col, width=2)
        d.arc([cx, cy - h, cx + w // 2, cy + h], 180, 360, fill=col, width=2)
        boxes.append((cx - w // 2, cy - h, w, 2 * h))
    return boxes


def band(score, strict_thr, loose_thr):
    """Score -> 'strict' | 'loose' | 'reject' (inclusive, as in hdc.Bank)."""
    if score >= strict_thr:
        return "strict"
    if score >= loose_thr:
        return "loose"
    return "reject"


def bbox_iou(a, b):
    """IoU of two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0
