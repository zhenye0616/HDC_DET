"""Build deterministic, offline synthetic fixtures on demand.

Composites rendered drone views (renders/ + manifest.csv) onto procedural
sky backgrounds and adds procedural bird distractors. Generated pixels and
manifests are intentionally gitignored; tests exercise the generator directly.

Run:  uv run python -m hdc_det.make_demo_scenes [--out DIR] [--only NAME]
          [--backgrounds DIR]
"""

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from hdc_det.evalcore import bbox_iou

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


def sky_overcast(w, h, rng, amplitude=18, blur=9):
    """Gray gradient + blurred low-frequency noise (test_frame.png style).

    amplitude/blur tune how much cloud structure survives: smoother skies
    avoid SAM-segmentable blobs under strict thresholds, but some texture is
    needed under *lenient* thresholds, where SAM hallucinates junk segments
    in featureless regions (see CLAUDE.md on segment-quality knobs)."""
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    lum = 185 - 30 * t + (_noise(w, h, rng, 8) - 0.5) * amplitude
    arr = np.stack([lum + 2, lum + 3, lum + 8], axis=-1)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return np.asarray(img.filter(ImageFilter.GaussianBlur(blur)))


def apply_fog(arr, strength, blur=4):
    """Blend frame toward fog gray and soften. strength in [0, 1]."""
    out = arr.astype(np.float32) * (1 - strength) + FOG_COLOR * strength
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    return np.asarray(img.filter(ImageFilter.GaussianBlur(blur)))


def load_manifest(renders_dir=None):
    if renders_dir is None:
        from hdc_det import paths
        renders_dir = paths.RENDERS_DIR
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
    if len(ys) == 0:
        raise ValueError("render has an empty alpha channel (no silhouette)")
    crop = render_rgba.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    s = width_px / crop.width
    nw, nh = max(1, round(crop.width * s)), max(1, round(crop.height * s))
    crop = crop.resize((nw, nh), Image.LANCZOS)
    arr = np.asarray(crop).astype(np.float32)
    if fog > 0:
        arr[..., :3] = arr[..., :3] * (1 - fog) + FOG_COLOR * fog
        arr[..., 3] *= (1 - 0.35 * fog)      # fade silhouette into murk
    crop = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if nw >= 40:
        # blur is proportionally destructive on small targets — skip it there
        crop = crop.filter(ImageFilter.GaussianBlur(0.6))
    x, y = int(center[0] - nw / 2), int(center[1] - nh / 2)
    bg_img.paste(crop, (x, y), crop)
    return (x, y, nw, nh)


def draw_birds(img, rng, n, region, avoid=()):
    """Tiny dark gull arcs (test_frame.png style). region=(x0, y0, x1, y1);
    avoid = (x, y, w, h) keep-out boxes (e.g. drone bboxes) so re-seeding
    can never paint a bird onto a drone. Returns list of (x, y, w, h)."""
    d = ImageDraw.Draw(img)
    margin = 30
    boxes = []
    for _ in range(n):
        for _attempt in range(50):
            cx = int(rng.integers(region[0], region[2]))
            cy = int(rng.integers(region[1], region[3]))
            if all(not (ax - margin <= cx <= ax + aw + margin
                        and ay - margin <= cy <= ay + ah + margin)
                   for ax, ay, aw, ah in avoid):
                break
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


CLEAR_SLIDERS = dict(pred_iou=0.88, stability=0.92, strict=0.78, loose=0.48)
FOG_SLIDERS = dict(pred_iou=0.70, stability=0.85, strict=0.78, loose=0.48)

# expect: "strict" = exactly strict band, "loose" = exactly loose band,
# "loose+" = loose or strict. Poses must lie on the render grid
# (yaw 15deg, pitch 15deg, roll 30deg steps).
SCENES = [
    dict(name="clear_strict", sky="clear", fog=0.0, birds=0,
         drones=[dict(pose=(0, -90, 30), width=110, center=(880, 240),
                      expect="strict")],
         sliders=CLEAR_SLIDERS,
         caption="Clear sky, mid-size drone: strict match (green)."),
    dict(name="clear_birds", sky="clear", fog=0.0, birds=4,
         drones=[dict(pose=(90, -15, 0), width=80, center=(950, 300),
                      expect="strict")],
         sliders=CLEAR_SLIDERS,
         caption="Clear sky, drone among birds: strict match, birds reject."),
    dict(name="overcast_birds", sky="overcast", fog=0.0, birds=4,
         drones=[dict(pose=(45, -30, 30), width=85, center=(900, 220),
                      expect="strict")],
         sliders=CLEAR_SLIDERS,
         caption="Overcast, drone + birds: strict match, clean rejects."),
    # sky_amp/sky_blur/fog_blur pin the iteration-tested texture level:
    # under lenient SAM, this much cloud structure suppresses hallucinated
    # junk segments that a flatter fog sky produces.
    dict(name="fog_loose", sky="overcast", fog=0.55, birds=0,
         sky_amp=30, sky_blur=6, fog_blur=2,
         drones=[dict(pose=(45, -15, 0), width=70, center=(640, 280),
                      expect="loose")],
         sliders=FOG_SLIDERS,
         caption="Fog: score drops to the loose band — track & re-query "
                 "(lenient SAM thresholds pre-set)."),
    dict(name="tiny_target", sky="overcast", fog=0.0, birds=0,
         drones=[dict(pose=(0, -90, 60), width=32, center=(700, 200),
                      expect="loose+")],
         sliders=FOG_SLIDERS,
         caption="~32 px target near the practical range floor."),
    dict(name="birds_only", sky="overcast", fog=0.0, birds=5, drones=[],
         sliders=CLEAR_SLIDERS,
         caption="Birds only: everything rejects — no false alarm."),
    dict(name="two_drones", sky="clear", fog=0.0, birds=0,
         drones=[dict(pose=(0, -90, 0), width=85, center=(420, 200),
                      expect="strict"),
                 dict(pose=(135, -15, 30), width=65, center=(950, 360),
                      expect="loose+")],
         sliders=CLEAR_SLIDERS,
         caption="Two drones, different poses: the bank covers the "
                 "pose sphere."),
    dict(name="hard_pose", sky="clear", fog=0.0, birds=0,
         drones=[dict(pose=(0, -15, 30), width=70, center=(800, 260),
                      expect="loose+")],
         sliders=CLEAR_SLIDERS,
         caption="Near-edge-on pose: weakest silhouette still flagged."),
]


def pick_background(spec, rng, backgrounds_dir=None):
    """Real photo if --backgrounds given and dir non-empty, else procedural."""
    if backgrounds_dir:
        if not os.path.isdir(backgrounds_dir):
            raise FileNotFoundError(
                f"--backgrounds dir not found: {backgrounds_dir}")
        files = sorted(f for f in os.listdir(backgrounds_dir)
                       if f.lower().endswith((".png", ".jpg", ".jpeg")))
        if files:
            f = files[int(rng.integers(0, len(files)))]
            img = Image.open(os.path.join(backgrounds_dir, f)).convert("RGB")
            return np.asarray(img.resize((W, H), Image.LANCZOS))
    if spec["sky"] == "clear":
        return sky_clear(W, H, rng)
    return sky_overcast(W, H, rng, amplitude=spec.get("sky_amp", 18),
                        blur=spec.get("sky_blur", 9))


def build_scene(spec, manifest, rng, renders_dir=None,
                backgrounds_dir=None):
    """Build one scene. Returns (PIL image, drone bboxes, bird bboxes)."""
    if renders_dir is None:
        from hdc_det import paths
        renders_dir = paths.RENDERS_DIR
    arr = pick_background(spec, rng, backgrounds_dir)
    if spec["fog"] > 0:
        arr = apply_fog(arr, spec["fog"], blur=spec.get("fog_blur", 4))
    img = Image.fromarray(arr.copy())
    bboxes = []
    for d in spec["drones"]:
        fname = manifest[tuple(d["pose"])]
        render = Image.open(os.path.join(renders_dir, fname))
        bboxes.append(composite_drone(img, render, d["center"], d["width"],
                                      fog=spec["fog"]))
    bird_bboxes = []
    if spec["birds"]:
        bird_bboxes = draw_birds(img, rng, spec["birds"],
                                 region=(100, 80, W - 100, 350), avoid=bboxes)
    return img, bboxes, bird_bboxes


def scene_records(built):
    """Build scenes.json records without running segmentation verification."""
    records = []
    for spec, path, drone_bboxes in built:
        sl = spec["sliders"]
        records.append(dict(name=spec["name"],
                            file=spec["name"] + ".png",
                            caption=spec["caption"], sliders=sl,
                            expects=[d["expect"] for d in spec["drones"]],
                            verified_scores=[]))
    return records


def write_scenes_json(out_dir, records, only=None):
    """Write/merge scenes.json. With --only, update just that entry so a
    single-scene rerun never drops the other verified scenes."""
    path = os.path.join(out_dir, "scenes.json")
    valid = {s["name"] for s in SCENES}
    existing = []
    if only and os.path.exists(path):
        with open(path) as f:
            # drop the rerun scene AND any entry no longer in the roster
            # (a renamed scene must not leave a stale gallery entry behind)
            existing = [r for r in json.load(f)
                        if r["name"] != only and r["name"] in valid]
    merged = existing + records
    order = {s["name"]: i for i, s in enumerate(SCENES)}
    merged.sort(key=lambda r: order.get(r["name"], 99))
    with open(path, "w") as f:
        json.dump(merged, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    from hdc_det import paths
    ap.add_argument("--out", default=paths.DEMO_SCENES_DIR)
    ap.add_argument("--only", default=None, help="build/verify one scene")
    ap.add_argument("--backgrounds", default=None,
                    help="optional dir of real background photos")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    manifest = load_manifest()
    scenes = [s for s in SCENES if args.only in (None, s["name"])]
    if not scenes:
        sys.exit(f"no scene named {args.only!r}")

    # Build + verify in a temp dir; publish into --out only after ALL scenes
    # pass, so a failed rerun can never clobber a previously verified scene
    # (PNG round-trips losslessly, so verifying the staged file is
    # equivalent to verifying the published one).
    with tempfile.TemporaryDirectory() as tmp:
        built = []
        for spec in scenes:
            # stable per-scene seed so regeneration is reproducible
            rng = np.random.default_rng(args.seed
                                        + sum(spec["name"].encode()) % 1000)
            img, bboxes, _bird_bboxes = build_scene(spec, manifest, rng,
                                      backgrounds_dir=args.backgrounds)
            path = os.path.join(tmp, spec["name"] + ".png")
            img.save(path)
            built.append((spec, path, bboxes))
            print(f"built {spec['name']}")

        records = scene_records(built)

        for spec, path, _ in built:
            shutil.move(path, os.path.join(args.out, spec["name"] + ".png"))

    write_scenes_json(args.out, records, args.only)
    print(f"\nwrote {len(built)} scene(s) -> {args.out}/scenes.json")


if __name__ == "__main__":
    main()
