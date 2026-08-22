"""Per-pose T-72 annotation, projected through render_sweep.py's OWN rig.

Verified prerequisite (repro_rig.py): driving render_sweep's functions
reproduces the shipped silhouettes with pixel-identical alpha, so coordinates
produced here are directly comparable with data/renders_t72/ masks.

Each annotation point is anchored to concrete VERTEX INDICES rather than a
re-derived transform, so points follow the geometry exactly however the rig
parents and deforms it.

Run from any checkout:
  blender --background --python tools/annotate_mesh.py -- \
    --model M.glb --out J.json
"""
import sys
import os
import re
import math
import json
import importlib.util

import bpy
from mathutils import Euler, Vector
from bpy_extras.object_utils import world_to_camera_view

ROOT = os.environ.get(
    "HDC_DET_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
SWEEP = os.path.join(ROOT, "tools/render_sweep.py")
ALIGN = (-90.0, 0.0, 0.0)
RES = 512
YAW_STEP, PITCH_STEP, ROLL_STEP = 15.0, 15.0, 30.0
WHEEL_K = 24            # vertices averaged to locate a wheel hub

PART_MAP = {
    ("turret", "canon"): "BARREL",
    ("turret", "turret"): "TURRET", ("turret", "base"): "TURRET",
    ("turret", "attach"): "TURRET", ("turret", "track"): "TURRET",
    ("T72", "base"): "HULL", ("T72", "turret"): "HULL",
    ("T72", "canon"): "HULL", ("T72", "attach"): "HULL",
    ("T72", "track"): "HULL",
    ("thing", "base"): "HULL", ("thing", "attach"): "HULL",
    ("wheels", "track"): "WHEELS",
    ("treads", "tread"): "TRACKS",
}
WHEEL_BONES = {
    "wheelA1": "wheelA1_09", "wheelA2": "wheelA2_010", "wheelA3": "wheelA3_011",
    "wheelA4": "wheelA4_00", "wheelA5": "wheelA5_012", "wheelA6": "wheelA6_013",
    "wheelA7": "wheelA7_014", "wheelA8": "wheelA8_015",
    "wheelB1": "wheelB1_016", "wheelB2": "wheelB2_017", "wheelB3": "wheelB3_018",
    "wheelB4": "wheelB4_019", "wheelB5": "wheelB5_020", "wheelB6": "wheelB6_021",
    "wheelB7": "wheelB7_022", "wheelB8": "wheelB8_023",
}
POINT_PART = {
    "barrel_tip": "BARREL", "barrel_mid": "BARREL", "barrel_base": "BARREL",
    "turret_top": "TURRET", "turret_rear": "TURRET",
    "hull_front": "HULL", "hull_rear": "HULL", "track_bottom": "TRACKS",
}
for _k in WHEEL_BONES:
    POINT_PART[_k] = "WHEELS"


def parse():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = argv[argv.index("--out") + 1]
    limit = int(argv[argv.index("--limit") + 1]) if "--limit" in argv else 0
    return argv[argv.index("--model") + 1], out, limit


def load_sweep():
    spec = importlib.util.spec_from_file_location("render_sweep", SWEEP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def part_of(obj):
    name = obj.data.name if obj.data else ""
    m = re.search(r"([A-Za-z0-9]+)\.smd_mtl_h1_t72_([a-z_]+?)(?:_woodland)", name)
    return PART_MAP.get((m.group(1), m.group(2).rstrip("_")), "UNASSIGNED") if m \
        else "UNASSIGNED"


def world_positions(objs):
    """[(object, [world Vector per vertex])] for the evaluated scene."""
    deps = bpy.context.evaluated_depsgraph_get()
    out = []
    for o in objs:
        eo = o.evaluated_get(deps)
        out.append((o, [o.matrix_world @ v.co for v in eo.data.vertices]))
    return out


def frange(a, b, s):
    n = int(round((b - a) / s))
    return [a + i * s for i in range(n + 1)]


def main():
    model, out_path, limit = parse()
    rs = load_sweep()
    rs.clear_scene()
    meshes = rs.import_model(model)
    rs.apply_static_alignment(meshes, ALIGN)

    groups = {}
    for o in meshes:
        groups.setdefault(part_of(o), []).append(o)
    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]

    # --- pick anchors as vertex indices, in the aligned rest frame ---------
    pos = {o.name: p for o, p in world_positions(meshes)}
    part_of_name = {o.name: part_of(o) for o in meshes}

    def group_pts(part):
        return [(o.name, i, p)
                for o in groups[part]
                for i, p in enumerate(pos[o.name])]

    allpts = [p for o in meshes for p in pos[o.name]]
    lo = [min(p[i] for p in allpts) for i in range(3)]
    hi = [max(p[i] for p in allpts) for i in range(3)]
    extent = [hi[i] - lo[i] for i in range(3)]
    LENGTH = max(range(3), key=lambda i: extent[i])
    HEIGHT = min(range(3), key=lambda i: extent[i])

    def centroid(part):
        pts = [p for _, _, p in group_pts(part)]
        return sum(pts, Vector((0, 0, 0))) / len(pts)

    UP = 1 if centroid("TURRET")[HEIGHT] > centroid("HULL")[HEIGHT] else -1
    FRONT = 1 if centroid("BARREL")[LENGTH] > centroid("HULL")[LENGTH] else -1

    def pick(part, axis, sign):
        o, i, _ = max(group_pts(part), key=lambda t: sign * t[2][axis])
        return [(o, i)]

    anchors = {
        "barrel_tip": pick("BARREL", LENGTH, FRONT),
        "barrel_base": pick("BARREL", LENGTH, -FRONT),
        "turret_top": pick("TURRET", HEIGHT, UP),
        "turret_rear": pick("TURRET", LENGTH, -FRONT),
        "hull_front": pick("HULL", LENGTH, FRONT),
        "hull_rear": pick("HULL", LENGTH, -FRONT),
        "track_bottom": pick("TRACKS", HEIGHT, -UP),
    }
    # wheel hubs: the K wheel vertices nearest each bone head
    bone_head = {}
    for arm in arms:
        for pb in arm.pose.bones:
            bone_head[pb.name] = arm.matrix_world @ pb.head
    wheel_pts = group_pts("WHEELS")
    for label, bone in WHEEL_BONES.items():
        h = bone_head[bone]
        near = sorted(wheel_pts, key=lambda t: (t[2] - h).length)[:WHEEL_K]
        anchors[label] = [(o, i) for o, i, _ in near]

    names = (["barrel_tip", "barrel_mid", "barrel_base", "turret_top",
              "turret_rear", "hull_front", "hull_rear"]
             + list(WHEEL_BONES) + ["track_bottom"])
    print(f"{len(names)} points; anchors resolved to vertex indices")

    # --- rig, exactly as the shipped sweep built it -----------------------
    pivot, center, radius = rs.build_rig(meshes)
    rs.setup_camera(center, radius)
    rs.setup_render(RES, os.path.dirname(out_path) or ".")
    sc = bpy.context.scene
    cam = sc.camera
    cam_y = cam.location[1]
    print(f"rig: center={[round(v, 4) for v in center]} radius={radius:.6f}")

    eps = radius * 0.012
    yaws = frange(0, 360 - YAW_STEP, YAW_STEP)
    pitches = frange(-90, 90, PITCH_STEP)
    rolls = frange(0, 360 - ROLL_STEP, ROLL_STEP)

    records = {}
    total = len(yaws) * len(pitches) * len(rolls)
    done = 0
    for yaw in yaws:
        for pitch in pitches:
            for roll in rolls:
                pivot.rotation_euler = Euler(
                    (math.radians(pitch), math.radians(roll), math.radians(yaw)),
                    "XYZ")
                bpy.context.view_layer.update()
                deps = bpy.context.evaluated_depsgraph_get()
                cur = {}
                for o in meshes:
                    eo = o.evaluated_get(deps)
                    cur[o.name] = (o.matrix_world, eo.data.vertices)

                world = {}
                for name, verts in anchors.items():
                    acc = Vector((0.0, 0.0, 0.0))
                    for oname, vi in verts:
                        mw, vs = cur[oname]
                        acc += mw @ vs[vi].co
                    world[name] = acc / len(verts)
                world["barrel_mid"] = (world["barrel_tip"]
                                       + world["barrel_base"]) / 2

                rows = {}
                for name in names:
                    w = world[name]
                    ndc = world_to_camera_view(sc, cam, w)
                    vis = False
                    for dx, dz in ((0, 0), (eps, 0), (-eps, 0), (0, eps), (0, -eps)):
                        hit, _, _, _, obj, _ = sc.ray_cast(
                            deps, Vector((w.x + dx, cam_y, w.z + dz)),
                            Vector((0.0, 1.0, 0.0)))
                        if hit and obj is not None and \
                                part_of_name.get(obj.name) == POINT_PART[name]:
                            vis = True
                            break
                    rows[name] = [round(ndc.x * RES, 2),
                                  round((1.0 - ndc.y) * RES, 2), 1 if vis else 0]
                records[f"y{int(yaw):03d}_p{int(pitch):+04d}_r{int(roll):03d}.png"] = rows
                done += 1
                if done % 500 == 0:
                    print(f"  {done}/{total}")
                if limit and done >= limit:
                    break
            if limit and done >= limit:
                break
        if limit and done >= limit:
            break

    json.dump({"mesh_id": "t72_sketchfab_glb_a",
               "model_filename": os.path.basename(model),
               "rig": {"center": list(center), "radius": radius,
                       "ortho_scale": 2.0 * radius * 1.1},
               "resolution": RES, "point_names": names,
               "point_part": POINT_PART, "poses": records},
              open(out_path, "w"), separators=(",", ":"))
    print(f"wrote {out_path}: {len(records)} poses x {len(names)} points")


main()
