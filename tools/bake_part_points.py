"""Bake mesh annotation into the runtime part-point sidecar.

`tools/annotate_mesh.py` (Blender) emits per-pose points in RENDER pixel
coordinates. The runtime never has the render PNGs, so this step converts each
point into the canonical 64x64 frame that `hdc_det.hdc.normalize_mask` produces
-- the one space a live mask and a bank memory share. After baking, placing a
point at inference needs only the live mask's own geometry.

Usage:
  uv run python tools/bake_part_points.py \
      --raw <annotate_mesh output>.json \
      --renders data/renders_t72 \
      --out data/annotations/t72_v1.points.json
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

from hdc_det.hdc import CANON                      # noqa: E402
from hdc_det.partpoints import (                   # noqa: E402
    SCHEMA_VERSION, canon_geometry, to_canonical,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", required=True,
                   help="annotate_mesh.py output (render-pixel coordinates)")
    p.add_argument("--renders", required=True,
                   help="the sweep directory whose masks define the geometry")
    p.add_argument("--out", required=True, help="runtime sidecar to write")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    args = parse_args()
    if os.path.exists(args.out) and not args.overwrite:
        raise SystemExit(f"refusing to overwrite {args.out}; pass --overwrite")

    with open(args.raw) as handle:
        raw = json.load(handle)
    poses = raw["poses"]
    names = raw["point_names"]

    baked = {}
    missing = []
    for key, rows in poses.items():
        render = os.path.join(args.renders, key)
        if not os.path.exists(render):
            missing.append(key)
            continue
        alpha = np.asarray(Image.open(render).convert("RGBA"))[..., 3] > 127
        geometry = canon_geometry(alpha)
        if geometry is None:
            missing.append(key)
            continue
        out_rows = {}
        for name in names:
            x, y, visible = rows[name]
            cx, cy = to_canonical((float(x), float(y)), geometry)
            out_rows[name] = [round(cx, 3), round(cy, 3), int(visible)]
        baked[key] = out_rows

    manifest = os.path.join(args.renders, "manifest.csv")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "canon": CANON,
        "mesh_id": raw.get("mesh_id", ""),
        "model_filename": raw.get("model_filename", ""),
        "renders_dir": os.path.basename(os.path.abspath(args.renders)),
        "render_manifest_sha256": (sha256_file(manifest)
                                   if os.path.exists(manifest) else ""),
        "resolution": raw.get("resolution"),
        "point_names": names,
        "point_part": raw["point_part"],
        "poses": baked,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(payload, handle, separators=(",", ":"), sort_keys=True)

    visible = sum(v[2] for rows in baked.values() for v in rows.values())
    total = sum(len(rows) for rows in baked.values())
    print(f"baked {len(baked)} poses x {len(names)} points -> {args.out}")
    print(f"  visible point-instances: {visible}/{total} "
          f"({visible / total * 100:.1f}%)")
    if missing:
        print(f"  WARNING: {len(missing)} poses had no render mask and were "
              f"dropped (first: {missing[0]})")


if __name__ == "__main__":
    main()
