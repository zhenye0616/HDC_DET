"""Blender headless render sweep for silhouette ground-truth generation.

Renders a 3D airframe model across a dense grid of yaw/pitch/roll rotations
at a single fixed distance, producing RGBA PNGs whose alpha channel is a
pixel-perfect silhouette mask (no segmentation of renders needed).

Usage:
  blender --background --python render_sweep.py -- \
      --model path/to/model.glb --out renders \
      [--yaw-step 15] [--pitch-step 15] [--roll-step 30] [--res 512]

Output:
  <out>/y{yaw:03d}_p{pitch:+03d}_r{roll:03d}.png   (RGBA, alpha = mask)
  <out>/manifest.csv                               (filename, yaw, pitch, roll)
"""

import argparse
import csv
import math
import os
import sys

import bpy
from mathutils import Euler


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--yaw-step", type=float, default=15.0)
    p.add_argument("--pitch-step", type=float, default=15.0)
    p.add_argument("--roll-step", type=float, default=30.0)
    p.add_argument("--res", type=int, default=512)
    return p.parse_args(argv)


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


def build_rig(meshes):
    """Parent all meshes to a pivot empty centered on the combined bounds."""
    deps = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in meshes:
        eo = o.evaluated_get(deps)
        pts += [o.matrix_world @ v.co for v in eo.data.vertices]
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    center = [(lo[i] + hi[i]) / 2 for i in range(3)]
    radius = max(math.dist(center, p) for p in pts)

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


def frange(start, stop, step):
    n = int(round((stop - start) / step))
    return [start + i * step for i in range(n + 1)]


def main():
    args = parse_args()
    clear_scene()
    meshes = import_model(os.path.abspath(args.model))
    pivot, center, radius = build_rig(meshes)
    setup_camera(center, radius)
    out_dir = os.path.abspath(args.out)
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
                bpy.context.scene.render.filepath = os.path.join(out_dir, name)
                bpy.ops.render.render(write_still=True)
                manifest.append((name, yaw, pitch, roll))
                done += 1
                if done % 100 == 0:
                    print(f"  {done}/{total}")

    with open(os.path.join(out_dir, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "yaw_deg", "pitch_deg", "roll_deg"])
        w.writerows(manifest)
    print(f"Done: {done} renders + manifest.csv in {out_dir}")


main()
