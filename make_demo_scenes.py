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
