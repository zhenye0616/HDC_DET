"""Render original-scene components at one diagnostic pose.

This preserves the original object transforms and global scene pivot.  It is
for determining which archived component creates the apparent drone shape;
the outputs are review evidence, not filtered candidate geometry.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import bpy
from mathutils import Euler


ASSET_ROOT = Path(__file__).resolve().parent
ROOT = ASSET_ROOT.parents[4]
sys.path.insert(0, str(ROOT / "tools"))

import render_sweep  # noqa: E402


MODEL = ASSET_ROOT / "extracted" / "source" / "shahed 136.glb"
OUT = ASSET_ROOT / "review_direct_components"

render_sweep.clear_scene()
meshes = render_sweep.import_model(str(MODEL))
pivot, center, radius = render_sweep.build_rig(meshes)
render_sweep.setup_camera(center, radius)
render_sweep.setup_render(512, str(OUT))
pivot.rotation_euler = Euler((math.radians(90), 0, 0), "XYZ")

for target in [None, *sorted(meshes, key=lambda obj: obj.name)]:
    for obj in meshes:
        obj.hide_render = target is not None and obj is not target
    label = "all" if target is None else target.name.replace(".", "_")
    bpy.context.scene.render.filepath = str(OUT / f"pitch_plus_90__{label}.png")
    bpy.ops.render.render(write_still=True)
