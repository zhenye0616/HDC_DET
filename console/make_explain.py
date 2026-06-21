"""Precompute per-candidate HDC "explain" blocks for the 8 demo scenes.

So the canned PM demo is INSTANT — clicking a candidate on a demo scene shows
the SAM-vs-no-SAM A/B and the HDC signal chain immediately, with no ~7.5s SAM
pause. Live uploaded video still computes explain per frame from the backend.

Hits the running backend's /api/detect (which returns segments[].explain),
selects the same candidates baked into the console (verified-count cap + NMS to
drop sub-masks), and writes console/assets/explain/<scene>.json keyed by the
candidate bbox string 'x,y w×h' (matching the HTML scene cands exactly).

Run (with `uv run python server.py` already up):
  uv run python console/make_explain.py
"""
import json
import os
import subprocess

API = "http://127.0.0.1:7799/api/detect"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCENES_DIR = os.path.join(HERE, "assets", "scenes")
OUT_DIR = os.path.join(HERE, "assets", "explain")


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def detect(scene_png):
    out = subprocess.run(
        ["curl", "-s", "-X", "POST", API, "-F", f"image=@{scene_png}"],
        capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    scenes = json.load(open(os.path.join(ROOT, "demo_scenes", "scenes.json")))
    vcount = {s["name"]: len(s.get("verified_scores", [])) for s in scenes}

    for name, n in vcount.items():
        png = os.path.join(SCENES_DIR, f"{name}.png")
        if not os.path.exists(png):
            print(f"  MISSING scene {png}")
            continue
        segs = [s for s in detect(png)["segments"] if s["verdict"] != "REJECT"]
        segs.sort(key=lambda s: -s["score"])
        kept = []
        for s in segs:
            if any(iou(s["bbox"], k["bbox"]) > 0.3 for k in kept):
                continue                                      # drop sub-masks
            kept.append(s)
        kept = kept[:n]                                       # cap to verified
        blocks = {}
        for s in kept:
            x, y, w, h = s["bbox"]
            key = f"{x},{y} {w}×{h}"                      # matches HTML cands
            blocks[key] = s["explain"]
        with open(os.path.join(OUT_DIR, f"{name}.json"), "w") as f:
            json.dump(blocks, f)
        print(f"{name}: {len(blocks)} candidate explain block(s) -> "
              f"assets/explain/{name}.json")


if __name__ == "__main__":
    main()
