"""Create review-only, per-object GLBs from the immutable MG download.

Run with Blender.  Outputs are derivatives for manual scene-contamination
inspection only and are not eligible memory-bank assets.
"""

from __future__ import annotations

import json
from pathlib import Path

import bpy


ASSET_ROOT = Path(__file__).resolve().parent
MODEL = ASSET_ROOT / "extracted" / "source" / "shahed 136.glb"
OUT = ASSET_ROOT / "review_objects"


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def safe_name(value: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in value)


clear_scene()
bpy.ops.import_scene.gltf(filepath=str(MODEL))
meshes = sorted(
    (obj for obj in bpy.context.scene.objects if obj.type == "MESH"),
    key=lambda obj: obj.name,
)
OUT.mkdir(parents=True, exist_ok=True)

summary = []
for obj in meshes:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    path = OUT / f"{safe_name(obj.name)}.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(path),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
    )
    summary.append(
        {
            "object_name": obj.name,
            "vertices": len(obj.data.vertices),
            "polygons": len(obj.data.polygons),
            "world_dimensions": [float(value) for value in obj.dimensions],
            "world_location": [float(value) for value in obj.matrix_world.translation],
            "review_glb": str(path.relative_to(ASSET_ROOT)),
        }
    )

(OUT / "object_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
)
