"""Bank discovery and manifest-driven memory visuals for the console API.

Every bank build writes a sibling ``<bank>.manifest.csv`` recording, per
memory, the source ``mask_path``, family (render / render_aug / real), source
group, and pose. This module turns that provenance into the data the console
needs to present ANY bank — the default Shahed bank or an HDC_BANK-switched
one — without baked-in per-class assets:

* :func:`list_banks` — the default bank plus every ``data/banks/*.npz``.
* :func:`sample_memories` — a family-stratified sample of a bank's memories.
* :func:`silhouette_thumb_png` — a tight-cropped light-on-transparent
  thumbnail rendered live from a memory's recorded mask file.
* :func:`nearest_render_row` — nearest render-sweep memory to a pose, for
  banks that have a render family (pose-sphere and matched-pose visuals).

Display only: nothing here participates in detection or verdicts.
"""

from __future__ import annotations

import csv
import io
import os
from typing import Any

import numpy as np
from PIL import Image

from hdc_det import paths

# Dedupe-pruned banks serialize their alias lists as one JSON field per kept
# row; heavily pruned sweeps exceed csv's 128 KiB default field limit.
csv.field_size_limit(1 << 25)

DEFAULT_BANK_ID = "shahed136"
DEFAULT_BANK_NAME = "Shahed-136"
_FG = (201, 212, 227)  # light silhouette on the dark console UI

_manifest_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}


def bank_id(bank_path: str) -> str:
    if os.path.abspath(bank_path) == os.path.abspath(paths.DEFAULT_BANK_PATH):
        return DEFAULT_BANK_ID
    return os.path.splitext(os.path.basename(bank_path))[0]


def bank_display_name(bank_path: str) -> str:
    bid = bank_id(bank_path)
    if bid == DEFAULT_BANK_ID:
        return DEFAULT_BANK_NAME
    return bid.replace("_", " ").title()


def manifest_path(bank_path: str) -> str:
    base, _ = os.path.splitext(os.path.abspath(bank_path))
    return base + ".manifest.csv"


def load_manifest(bank_path: str) -> list[dict[str, Any]]:
    """Manifest rows for a bank, one per retained memory (aliases dropped).

    Returns [] when the bank has no manifest. Rows carry int ``index``,
    ``family``, ``source_group``, ``mask_path`` and float pose fields.
    """
    path = manifest_path(bank_path)
    if not os.path.isfile(path):
        return []
    mtime = os.path.getmtime(path)
    cached = _manifest_cache.get(path)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    rows: list[dict[str, Any]] = []
    seen: set[int] = set()
    with open(path, newline="", encoding="utf-8-sig") as f:
        for raw in csv.DictReader(f):
            try:
                index = int(raw.get("index", ""))
            except ValueError:
                continue
            if index in seen:  # dedupe-alias rows share the kept row's index
                continue
            seen.add(index)
            try:
                pose = [float(raw.get("yaw_deg") or 0.0),
                        float(raw.get("pitch_deg") or 0.0),
                        float(raw.get("roll_deg") or 0.0)]
            except ValueError:
                pose = [0.0, 0.0, 0.0]
            rows.append({
                "index": index,
                "family": raw.get("family", ""),
                "source_group": raw.get("source_group", ""),
                "mask_path": raw.get("mask_path", ""),
                "pose": pose,
                "pose_source": raw.get("pose", ""),
            })
    rows.sort(key=lambda r: r["index"])
    _manifest_cache[path] = (mtime, rows)
    return rows


def bank_summary(bank_path: str, *, active: bool) -> dict[str, Any]:
    rows = load_manifest(bank_path)
    families: dict[str, int] = {}
    for row in rows:
        families[row["family"]] = families.get(row["family"], 0) + 1
    views = len(rows)
    if not rows:
        try:
            with np.load(bank_path, allow_pickle=False) as z:
                views = int(z["poses"].shape[0])
        except Exception:
            views = 0
    return {
        "id": bank_id(bank_path),
        "name": bank_display_name(bank_path),
        "path": os.path.abspath(bank_path),
        "views": views,
        "families": families,
        "has_pose_sweep": families.get("render", 0) > 0,
        "has_manifest": bool(rows),
        "active": bool(active),
    }


def list_banks(active_path: str) -> list[dict[str, Any]]:
    """The default bank plus every data/banks/*.npz, active one flagged."""
    found: list[str] = []
    if os.path.isfile(paths.DEFAULT_BANK_PATH):
        found.append(paths.DEFAULT_BANK_PATH)
    if os.path.isdir(paths.BANKS_DIR):
        for name in sorted(os.listdir(paths.BANKS_DIR)):
            if name.endswith(".npz"):
                found.append(os.path.join(paths.BANKS_DIR, name))
    active_abs = os.path.abspath(active_path)
    if os.path.isfile(active_abs) and active_abs not in (
            os.path.abspath(p) for p in found):
        found.append(active_abs)
    return [bank_summary(p, active=os.path.abspath(p) == active_abs)
            for p in found]


def sample_memories(bank_path: str, limit: int = 60) -> list[dict[str, Any]]:
    """Family-stratified, evenly spaced sample of a bank's memories."""
    rows = load_manifest(bank_path)
    if not rows or limit <= 0:
        return []
    by_family: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_family.setdefault(row["family"], []).append(row)
    share = max(1, limit // max(1, len(by_family)))
    sampled: list[dict[str, Any]] = []
    for family_rows in by_family.values():
        n = min(share, len(family_rows))
        idxs = np.linspace(0, len(family_rows) - 1, n).round().astype(int)
        sampled.extend(family_rows[i] for i in dict.fromkeys(idxs.tolist()))
    sampled.sort(key=lambda r: r["index"])
    return sampled[:limit]


def memory_row(bank_path: str, index: int) -> dict[str, Any] | None:
    for row in load_manifest(bank_path):
        if row["index"] == index:
            return row
    return None


def resolve_mask_path(mask_path: str) -> str:
    """Resolve a manifest mask after the runtime has been relocated.

    Bank manifests are provenance records and may contain the absolute path
    from the machine that built the bank. Runtime packages preserve the
    path's ``data/...`` suffix, so a missing recorded path is safely rebased
    below the active project root. The original string is returned when no
    packaged counterpart exists, preserving the existing fail-closed 404.
    """
    if os.path.isfile(mask_path):
        return mask_path
    normalized = mask_path.replace("\\", "/")
    if normalized.startswith("data/"):
        relative = normalized
    elif "/data/" in normalized:
        relative = "data/" + normalized.rsplit("/data/", 1)[1]
    else:
        return mask_path
    candidate = os.path.abspath(os.path.join(paths.ROOT, *relative.split("/")))
    root = os.path.abspath(paths.ROOT)
    try:
        inside_root = os.path.commonpath((root, candidate)) == root
    except ValueError:
        inside_root = False
    if inside_root and os.path.isfile(candidate):
        return candidate
    return mask_path


def _mask_bool(mask_path: str) -> np.ndarray | None:
    try:
        im = Image.open(resolve_mask_path(mask_path))
    except Exception:
        return None
    if "A" in im.getbands():
        return np.asarray(im.getchannel("A")) > 127
    return np.asarray(im.convert("L")) > 127


def silhouette_thumb_png(mask_path: str, *, pad_frac: float = 0.12,
                         max_side: int = 256) -> bytes | None:
    """Mask file -> tight-cropped light-on-transparent RGBA PNG bytes."""
    mask = _mask_bool(mask_path)
    if mask is None:
        return None
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    ph = int((y1 - y0 + 1) * pad_frac) + 1
    pw = int((x1 - x0 + 1) * pad_frac) + 1
    y0, y1 = max(0, y0 - ph), min(mask.shape[0], y1 + ph + 1)
    x0, x1 = max(0, x0 - pw), min(mask.shape[1], x1 + pw + 1)
    crop = mask[y0:y1, x0:x1]
    rgba = np.zeros((*crop.shape, 4), dtype=np.uint8)
    rgba[crop] = (*_FG, 235)
    im = Image.fromarray(rgba, "RGBA")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((max(1, round(im.width * s)),
                        max(1, round(im.height * s))), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _ang(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def nearest_render_row(bank_path: str, yaw: float, pitch: float,
                       roll: float = 0.0) -> dict[str, Any] | None:
    """Nearest render-family memory to a pose (None without a render family)."""
    best, best_d = None, None
    for row in load_manifest(bank_path):
        if row["family"] != "render":
            continue
        p = row["pose"]
        d = _ang(p[0], yaw) + abs(p[1] - pitch) + _ang(p[2], roll)
        if best_d is None or d < best_d:
            best, best_d = row, d
    return best


__all__ = [
    "DEFAULT_BANK_ID",
    "DEFAULT_BANK_NAME",
    "bank_display_name",
    "bank_id",
    "bank_summary",
    "list_banks",
    "load_manifest",
    "manifest_path",
    "memory_row",
    "nearest_render_row",
    "resolve_mask_path",
    "sample_memories",
    "silhouette_thumb_png",
]
