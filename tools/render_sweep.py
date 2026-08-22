"""Blender headless render sweep for silhouette ground-truth generation.

Renders a 3D airframe model across a dense grid of yaw/pitch/roll rotations
at a single fixed distance, producing RGBA PNGs whose alpha channel is a
pixel-perfect silhouette mask (no segmentation of renders needed).

Usage:
  blender --background --python render_sweep.py -- \
      --model path/to/model.glb --out renders \
      --mesh-id stable_mesh_id --mesh-lineage audited_lineage \
      --asset-id registry_asset_id \
      [--align-x 0] [--align-y 0] [--align-z 0] \
      [--yaw-step 15] [--pitch-step 15] [--roll-step 30] [--res 512]

Output:
  <out>/y{yaw:03d}_p{pitch:+03d}_r{roll:03d}.png   (RGBA, alpha = mask)
  <out>/manifest.csv                               (pose + provenance per view)
  <out>/render_config.json                         (hash-bound sweep contract)

Authoring axes are not assumed to agree across public meshes.  The static
``--align-*`` rotation is applied before labeled pose rotations so that two
rows with the same yaw/pitch/roll can provide honest cross-model evidence.
Existing sweep products are refused unless ``--overwrite`` is explicit.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys

import bpy
from mathutils import Euler, Matrix


POSE_CONVENTION = (
    "camera_-Y__euler_XYZ_pitch_roll_yaw__static_alignment_prepose_v1"
)
SCHEMA_VERSION = 2


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--yaw-step", type=float, default=15.0)
    p.add_argument("--pitch-step", type=float, default=15.0)
    p.add_argument("--roll-step", type=float, default=30.0)
    p.add_argument("--res", type=int, default=512)
    p.add_argument(
        "--align-x", type=float, default=0.0,
        help="static model-axis correction about X, in degrees",
    )
    p.add_argument(
        "--align-y", type=float, default=0.0,
        help="static model-axis correction about Y, in degrees",
    )
    p.add_argument(
        "--align-z", type=float, default=0.0,
        help="static model-axis correction about Z, in degrees",
    )
    p.add_argument("--mesh-id", default="")
    p.add_argument("--mesh-lineage", default="")
    p.add_argument("--asset-id", default="")
    p.add_argument(
        "--overwrite", action="store_true",
        help="replace an existing sweep manifest/config in --out",
    )
    args = p.parse_args(argv)
    validate_args(args, p)
    return args


def validate_args(args, parser):
    if not os.path.isfile(args.model):
        parser.error(f"model does not exist: {args.model}")
    if args.res <= 0:
        parser.error("--res must be positive")
    for name, step, span in (
        ("yaw", args.yaw_step, 360.0),
        ("pitch", args.pitch_step, 180.0),
        ("roll", args.roll_step, 360.0),
    ):
        if not math.isfinite(step) or step <= 0:
            parser.error(f"--{name}-step must be finite and positive")
        bins = span / step
        if not math.isclose(bins, round(bins), rel_tol=0.0, abs_tol=1e-9):
            parser.error(
                f"--{name}-step must divide {span:g} degrees exactly"
            )
    alignment = (args.align_x, args.align_y, args.align_z)
    if not all(math.isfinite(value) for value in alignment):
        parser.error("alignment angles must be finite")
    identity = (args.mesh_id, args.mesh_lineage, args.asset_id)
    if not all(value and value.strip() for value in identity):
        parser.error(
            "--mesh-id, --mesh-lineage, and --asset-id must all be supplied "
            "as non-empty provenance identifiers"
        )


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def import_model(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=path)
    else:
        raise ValueError(f"Unsupported model format: {ext}")
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("No mesh objects found after import")
    return meshes


def combined_bounds(meshes):
    deps = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in meshes:
        eo = o.evaluated_get(deps)
        pts += [o.matrix_world @ v.co for v in eo.data.vertices]
    if not pts:
        raise RuntimeError("Imported model contains no mesh vertices")
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    center = [(lo[i] + hi[i]) / 2 for i in range(3)]
    radius = max(math.dist(center, p) for p in pts)
    if not math.isfinite(radius) or radius <= 0:
        raise RuntimeError("Imported model has invalid or zero-size bounds")
    return center, radius


def apply_static_alignment(meshes, alignment_deg):
    """Rotate imported geometry around its bounds before labeled poses.

    Public meshes use arbitrary authoring axes.  The stored yaw/pitch/roll
    labels are comparable across meshes only after this explicit correction.
    Applying it to the object world matrices keeps the later pose pivot and
    pose manifest in one canonical coordinate system.
    """
    center, _radius = combined_bounds(meshes)
    rotation = Euler(
        tuple(math.radians(value) for value in alignment_deg), "XYZ"
    ).to_matrix().to_4x4()
    transform = (
        Matrix.Translation(center)
        @ rotation
        @ Matrix.Translation(tuple(-value for value in center))
    )
    for obj in meshes:
        obj.matrix_world = transform @ obj.matrix_world
    bpy.context.view_layer.update()


def build_rig(meshes):
    """Parent all meshes to a pivot empty centered on the combined bounds."""
    center, radius = combined_bounds(meshes)

    pivot = bpy.data.objects.new("pivot", None)
    bpy.context.collection.objects.link(pivot)
    pivot.location = center
    for o in meshes:
        o.parent = pivot
        o.matrix_parent_inverse = pivot.matrix_world.inverted()
    return pivot, center, radius


def setup_camera(center, radius):
    cam_data = bpy.data.cameras.new("cam")
    cam_data.type = "ORTHO"
    # Margin so the silhouette never clips at any rotation.
    cam_data.ortho_scale = 2.0 * radius * 1.1
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = (center[0], center[1] - 10 * radius, center[2])
    cam.rotation_euler = Euler((math.radians(90), 0, 0), "XYZ")
    cam_data.clip_end = 100 * radius
    bpy.context.scene.camera = cam


def setup_render(res, out_dir):
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.render.film_transparent = True
    sc.render.resolution_x = res
    sc.render.resolution_y = res
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    os.makedirs(out_dir, exist_ok=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_sha256(value):
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def refuse_existing_sweep(out_dir, overwrite):
    products = (
        os.path.join(out_dir, "manifest.csv"),
        os.path.join(out_dir, "render_config.json"),
    )
    existing = [path for path in products if os.path.exists(path)]
    if existing and not overwrite:
        joined = ", ".join(existing)
        raise FileExistsError(
            f"Refusing to overwrite existing sweep products: {joined}; "
            "pass --overwrite explicitly"
        )


def frange(start, stop, step):
    n = int(round((stop - start) / step))
    return [start + i * step for i in range(n + 1)]


def main():
    args = parse_args()
    model_path = os.path.abspath(args.model)
    out_dir = os.path.abspath(args.out)
    refuse_existing_sweep(out_dir, args.overwrite)
    model_sha256 = sha256_file(model_path)
    alignment = (args.align_x, args.align_y, args.align_z)

    clear_scene()
    meshes = import_model(model_path)
    apply_static_alignment(meshes, alignment)
    pivot, center, radius = build_rig(meshes)
    setup_camera(center, radius)
    setup_render(args.res, out_dir)

    yaws = frange(0, 360 - args.yaw_step, args.yaw_step)
    pitches = frange(-90, 90, args.pitch_step)
    rolls = frange(0, 360 - args.roll_step, args.roll_step)
    total = len(yaws) * len(pitches) * len(rolls)
    print(f"Rendering {total} views "
          f"({len(yaws)} yaw x {len(pitches)} pitch x {len(rolls)} roll)")

    manifest = []
    done = 0
    for yaw in yaws:
        for pitch in pitches:
            for roll in rolls:
                pivot.rotation_euler = Euler(
                    (math.radians(pitch), math.radians(roll),
                     math.radians(yaw)), "XYZ")
                name = f"y{int(yaw):03d}_p{int(pitch):+04d}_r{int(roll):03d}.png"
                image_path = os.path.join(out_dir, name)
                bpy.context.scene.render.filepath = image_path
                bpy.ops.render.render(write_still=True)
                manifest.append((
                    name,
                    sha256_file(image_path),
                    yaw,
                    pitch,
                    roll,
                    model_sha256,
                    args.align_x,
                    args.align_y,
                    args.align_z,
                    args.mesh_id,
                    args.mesh_lineage,
                    args.asset_id,
                    POSE_CONVENTION,
                ))
                done += 1
                if done % 100 == 0:
                    print(f"  {done}/{total}")

    with open(os.path.join(out_dir, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "filename",
            "png_sha256",
            "yaw_deg",
            "pitch_deg",
            "roll_deg",
            "model_sha256",
            "align_x_deg",
            "align_y_deg",
            "align_z_deg",
            "mesh_id",
            "mesh_lineage",
            "asset_id",
            "pose_convention",
        ])
        w.writerows(manifest)

    manifest_path = os.path.join(out_dir, "manifest.csv")
    config = {
        "schema_version": SCHEMA_VERSION,
        "model_filename": os.path.basename(model_path),
        "model_sha256": model_sha256,
        "mesh_id": args.mesh_id,
        "mesh_lineage": args.mesh_lineage,
        "asset_id": args.asset_id,
        "alignment_deg": {
            "x": args.align_x,
            "y": args.align_y,
            "z": args.align_z,
        },
        "pose_convention": POSE_CONVENTION,
        "grid": {
            "yaw_step": args.yaw_step,
            "pitch_step": args.pitch_step,
            "roll_step": args.roll_step,
        },
        "resolution": args.res,
        "render_count": done,
        "blender_version": bpy.app.version_string,
        "manifest_sha256": sha256_file(manifest_path),
    }
    config["config_sha256"] = stable_sha256(config)
    with open(os.path.join(out_dir, "render_config.json"), "w") as f:
        json.dump(config, f, indent=2, sort_keys=True)
        f.write("\n")
    print(
        f"Done: {done} renders + manifest.csv + render_config.json in "
        f"{out_dir}"
    )


if __name__ == "__main__":
    main()
