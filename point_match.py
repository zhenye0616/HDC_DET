"""Contour point matching for SAM2 silhouette verification.

This module is deliberately classical and lightweight: it turns binary masks
into normalized contour point clouds, then compares them with symmetric Chamfer
distance. HDC remains the fast bank lookup; point matching only verifies or
rescues HDC top-K candidates.
"""
import csv
import os

import numpy as np
from PIL import Image


POINT_SAMPLES = 96
POINT_MATCH_TOPK = 12
POINT_MATCH_MIN_HDC = 0.50
POINT_MATCH_DEBUG_SCORE = 0.58
POINT_MATCH_ACCEPT_SCORE = 0.64


def _largest_contour(mask):
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return None
    try:
        import cv2
        m = mask.astype(np.uint8) * 255
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea).reshape(-1, 2)
        if len(c) < 3:
            return None
        return c.astype(np.float32)
    except Exception:
        ys, xs = np.nonzero(mask)
        if len(xs) < 3:
            return None
        boundary = []
        h, w = mask.shape[:2]
        for y, x in zip(ys, xs):
            y0, y1 = max(0, y - 1), min(h, y + 2)
            x0, x1 = max(0, x - 1), min(w, x + 2)
            if mask[y0:y1, x0:x1].sum() < (y1 - y0) * (x1 - x0):
                boundary.append((x, y))
        if len(boundary) < 3:
            return None
        return np.asarray(boundary, dtype=np.float32)


def _resample_closed(points, n=POINT_SAMPLES):
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 3:
        return None
    closed = np.vstack([pts, pts[0]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 1e-6:
        return None
    dist = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, total, int(n), endpoint=False)
    out = []
    j = 0
    for t in targets:
        while j + 1 < len(dist) and dist[j + 1] < t:
            j += 1
        span = max(1e-6, dist[j + 1] - dist[j])
        a = (t - dist[j]) / span
        out.append((1.0 - a) * closed[j] + a * closed[j + 1])
    return np.asarray(out, dtype=np.float32)


def mask_points(mask, n=POINT_SAMPLES):
    """Return centered, scale-normalized contour points for a binary mask."""
    contour = _largest_contour(mask)
    pts = _resample_closed(contour, n=n) if contour is not None else None
    if pts is None:
        return None
    pts = pts - pts.mean(axis=0, keepdims=True)
    scale = float(np.sqrt((pts * pts).sum(axis=1).mean()))
    if scale <= 1e-6:
        return None
    return pts / scale


def symmetric_chamfer(a, b):
    """Symmetric nearest-neighbor distance between two normalized point sets."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.size == 0 or b.size == 0:
        return float("inf")
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
    da = np.sqrt(d2.min(axis=1)).mean()
    db = np.sqrt(d2.min(axis=0)).mean()
    return float(0.5 * (da + db))


def point_score(distance):
    if not np.isfinite(distance):
        return 0.0
    return float(np.exp(-3.2 * max(0.0, distance)))


def _load_render_points(render_dir, n=POINT_SAMPLES):
    manifest = os.path.join(render_dir, "manifest.csv")
    with open(manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    points = []
    for row in rows:
        path = os.path.join(render_dir, row["filename"])
        alpha = np.asarray(Image.open(path).getchannel("A")) > 127
        points.append(mask_points(alpha, n=n))
    return points


class PointMatcher:
    """Cached rendered-bank contour matcher."""

    def __init__(self, render_points, sample_count=POINT_SAMPLES):
        self.render_points = list(render_points)
        self.sample_count = int(sample_count)

    @classmethod
    def from_render_dir(cls, render_dir="renders", sample_count=POINT_SAMPLES):
        return cls(_load_render_points(render_dir, n=sample_count),
                   sample_count=sample_count)

    def match(self, mask, candidates):
        """Compare ``mask`` against HDC top-K candidates.

        ``candidates`` are dictionaries with at least ``index``, ``score`` and
        ``pose`` fields. Returns the best point-match record, or None.
        """
        q = mask_points(mask, n=self.sample_count)
        if q is None:
            return None
        best = None
        for cand in candidates or []:
            idx = int(cand.get("index", -1))
            if idx < 0 or idx >= len(self.render_points):
                continue
            ref = self.render_points[idx]
            if ref is None:
                continue
            dist = symmetric_chamfer(q, ref)
            score = point_score(dist)
            if best is None or score > best["point_score"]:
                best = {
                    "point_score": round(float(score), 4),
                    "point_distance": round(float(dist), 4),
                    "bank_index": idx,
                    "hdc_score": round(float(cand.get("score", 0.0)), 4),
                    "hdc_verdict": cand.get("verdict"),
                    "pose": [round(float(p), 1) for p in cand.get("pose", [])],
                }
        return best
