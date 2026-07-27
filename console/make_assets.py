"""Generate the console's offline assets from the repo's REAL ground truth.

The console (`Drone Detection Console.dc.html`) references two asset families,
both of which are derived here from artifacts that already exist in the repo:

  assets/scenes/<name>.png   <- copied from demo_scenes/ (the 8 verified scenes)
  assets/sil/r_y<yaw>_p<pit>.png , roll_r<roll>.png
                             <- silhouettes (alpha channel) of renders/ views,
                                tight-cropped, light-on-transparent thumbnails

The pose grid the HTML draws: yaw in {0,45,...,315} x pitch in {90,...,-90} at
roll 0, plus a roll strip {0,30,...,330} at yaw 0 / pitch 0. Filenames follow the
HTML's pad3()/pitchFile() convention exactly.

Run from the repo root:  uv run python console/make_assets.py
"""
import csv
import os
import shutil

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RENDERS = os.path.join(ROOT, "data", "renders")
DEMO = os.path.join(ROOT, "assets", "demo_scenes")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

YAWS = [0, 45, 90, 135, 180, 225, 270, 315]
PITCHES = [90, 60, 30, 0, -30, -60, -90]
ROLLS = [30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]
SCENES = ["clear_strict", "clear_birds", "overcast_birds", "fog_loose",
          "tiny_target", "two_drones", "hard_pose", "birds_only"]

FG = (201, 212, 227)          # light silhouette to read on the dark UI


def pad3(n):
    n = abs(int(n))
    return f"00{n}" if n < 10 else (f"0{n}" if n < 100 else f"{n}")


def pitch_file(p):
    return f"p{pad3(p)}" if p >= 0 else f"p-{pad3(-p)}"


def load_index():
    """(yaw,pitch,roll) -> render filename, from manifest.csv."""
    idx = {}
    with open(os.path.join(RENDERS, "manifest.csv")) as f:
        for r in csv.DictReader(f):
            key = (round(float(r["yaw_deg"])), round(float(r["pitch_deg"])),
                   round(float(r["roll_deg"])))
            idx[key] = r["filename"]
    return idx


def silhouette_thumb(render_path, pad_frac=0.12, max_side=256):
    """Alpha channel -> tight-cropped light-on-transparent RGBA thumbnail."""
    alpha = np.asarray(Image.open(render_path).getchannel("A")) > 127
    ys, xs = np.nonzero(alpha)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    ph = int((y1 - y0 + 1) * pad_frac) + 1
    pw = int((x1 - x0 + 1) * pad_frac) + 1
    y0, y1 = max(0, y0 - ph), min(alpha.shape[0], y1 + ph + 1)
    x0, x1 = max(0, x0 - pw), min(alpha.shape[1], x1 + pw + 1)
    crop = alpha[y0:y1, x0:x1]
    rgba = np.zeros((*crop.shape, 4), dtype=np.uint8)
    rgba[crop] = (*FG, 235)
    im = Image.fromarray(rgba, "RGBA")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))),
                       Image.BILINEAR)
    return im


def main():
    os.makedirs(os.path.join(OUT, "sil"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "scenes"), exist_ok=True)
    idx = load_index()

    def emit(key, out_name):
        fn = idx.get(key)
        if fn is None:
            print(f"  MISSING render for {key} -> {out_name}")
            return
        im = silhouette_thumb(os.path.join(RENDERS, fn))
        if im is None:
            print(f"  empty silhouette {key} -> {out_name}")
            return
        im.save(os.path.join(OUT, "sil", out_name))

    n = 0
    for y in YAWS:
        for p in PITCHES:
            emit((y % 360, p, 0), f"r_y{pad3(y)}_{pitch_file(p)}.png")
            n += 1
    for d in ROLLS:
        emit((0, 0, d), f"roll_r{pad3(d)}.png")
        n += 1
    print(f"silhouettes: wrote {n} thumbnails to {OUT}/sil")

    sc = 0
    for name in SCENES:
        src = os.path.join(DEMO, f"{name}.png")
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(OUT, "scenes", f"{name}.png"))
            sc += 1
        else:
            print(f"  MISSING scene {src}")
    print(f"scenes: copied {sc}/{len(SCENES)} to {OUT}/scenes")


if __name__ == "__main__":
    main()
