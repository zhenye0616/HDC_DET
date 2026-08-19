# T-72 Real-Footage Barrel-Point Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce the project's first real-footage barrel-point placement benchmark from a new, independent-site T-72 clip, then fix the pose-provenance defect it is expected to expose.

**Architecture:** Reuse `tools/build_eval_corpus.py` to freeze SAM2 masks once per clip window, so every measurement reads the same bytes. A new bank-independent extractor derives barrel-tip ground truth from mask geometry alone. A new evaluator scores the existing annotation-driven placement against that ground truth, split by the winning memory's `pose_confidence`. Only if that split confirms the diagnosis does Task 6 add a render-restricted display-pose query.

**Tech Stack:** Python 3.12, numpy, scipy.ndimage, Pillow, pytest, uv. Existing modules: `hdc_det.partpoints`, `hdc_det.hdc.Bank`, `hdc_det.pipeline`, `tools/build_eval_corpus.py`.

## Global Constraints

- Scope is **T-72 only**. Do not touch the Shahed or BMP-1 paths.
- Part points **must not** enter the detection verdict. `tests/test_partpoints_isolation.py` must pass **unchanged** — do not edit that file.
- All measurement reads **frozen masks** from `footage/eval_corpus`. Never re-propagate SAM2 per evaluation: SAM2 on MPS drifts a few thousandths run-to-run and the numbers stop being comparable.
- Join frames on the **native frame index** (`manifest.csv` column `frame`, `run.json` field `rec["index"]`), never on list position. `frames_from_video` yields native indices `0, 5, 10 …`; pairing record *n* with native frame *n* produced a completely false conclusion on 2026-08-19.
- Ground-truth extraction must not read the bank, the pose, or the annotation sidecar. If it does, the benchmark grades the overlay against itself.
- Bank encoder constants in `hdc_det/hdc.py` stay untouched (no rebuild of `bank.npz`).
- New offline code lives in `tools/`, not `src/hdc_det/`, so it stays out of the runtime import graph that `scripts/pack_runtime.py` walks.
- Run `uv run python -m pytest` green before claiming any task complete.

---

### Task 1: Stage the clip and freeze its masks

**Files:**
- Create: `footage/clips/source/DJI_20250306125650_0002_W.MP4` (copy)
- Create: `footage/clips/real/t72_range_a20s.mp4`, `footage/clips/real/t72_range_b20s.mp4`
- Modify: `footage/README.md`
- Create: `footage/eval_corpus/masks/t72_range_a20s/`, `footage/eval_corpus/masks/t72_range_b20s/` (tool output)

**Interfaces:**
- Consumes: nothing.
- Produces: two clip ids `t72_range_a20s` and `t72_range_b20s` in `footage/eval_corpus/manifest.csv`, with columns `mask_path, clip_id, label, domain, group, suspect, row, frame, area, bbox_x, bbox_y, bbox_w, bbox_h`. Later tasks read masks via `mask_path` and join on `frame`.

- [ ] **Step 1: Copy the source clip**

```bash
mkdir -p footage/clips/source
cp "/Users/zhenye/Desktop/DJI_20250306125650_0002_W.MP4" \
   footage/clips/source/DJI_20250306125650_0002_W.MP4
```

- [ ] **Step 2: Build a contact sheet to choose the two windows**

```bash
ffmpeg -v error -i footage/clips/source/DJI_20250306125650_0002_W.MP4 \
  -vf "select='not(mod(n\,150))',scale=320:-1,tile=8x4,drawtext=text='%{n}'" \
  -frames:v 1 -y /tmp/t72_range_pick.png
```

Open `/tmp/t72_range_pick.png`. Pick two 20-second windows:
- **Window a** — the tank large and oblique in frame (side or three-quarter view, barrel silhouetted against background).
- **Window b** — the tank small and near-top-down (barrel over the hull, compact outline).

Record the chosen start seconds as `START_A` and `START_B`.

- [ ] **Step 3: Cut the two windows**

```bash
ffmpeg -v error -ss $START_A -t 20 -i footage/clips/source/DJI_20250306125650_0002_W.MP4 \
  -c:v libx264 -crf 18 -an -y footage/clips/real/t72_range_a20s.mp4
ffmpeg -v error -ss $START_B -t 20 -i footage/clips/source/DJI_20250306125650_0002_W.MP4 \
  -c:v libx264 -crf 18 -an -y footage/clips/real/t72_range_b20s.mp4
```

- [ ] **Step 4: Find each window's seed box**

```bash
uv run python - <<'EOF'
import sys; sys.path.insert(0, "src")
from hdc_det.framesource import frames_from_video
from PIL import Image
for tag in ("a", "b"):
    idx, frame = next(iter(frames_from_video(
        f"footage/clips/real/t72_range_{tag}20s.mp4", fps=6.0, max_long_side=1024)))
    Image.fromarray(frame).save(f"/tmp/seed_{tag}.png")
    print(tag, "native index", idx, "size", frame.shape)
EOF
```

Open `/tmp/seed_a.png` and `/tmp/seed_b.png`, read off the tank's bounding box in those (already processed, long-side 1024) coordinates. Record as `x1 y1 x2 y2` per window.

- [ ] **Step 5: Freeze the masks with the existing corpus builder**

```bash
uv run python tools/build_eval_corpus.py \
  --video footage/clips/real/t72_range_a20s.mp4 --clip-id t72_range_a20s \
  --label pos --domain real --group t72_range \
  --seed-frame 0 --seed-box $A_X1 $A_Y1 $A_X2 $A_Y2 \
  --fps 6 --max-long-side 1024

uv run python tools/build_eval_corpus.py \
  --video footage/clips/real/t72_range_b20s.mp4 --clip-id t72_range_b20s \
  --label pos --domain real --group t72_range \
  --seed-frame 0 --seed-box $B_X1 $B_Y1 $B_X2 $B_Y2 \
  --fps 6 --max-long-side 1024
```

- [ ] **Step 6: Verify the corpus rows landed and the masks are on the tank**

```bash
uv run python - <<'EOF'
import csv, collections, numpy as np
from PIL import Image
rows = [r for r in csv.DictReader(open("footage/eval_corpus/manifest.csv"))
        if r["clip_id"].startswith("t72_range_")]
by = collections.Counter(r["clip_id"] for r in rows)
print(dict(by))
assert by, "no t72_range rows in the manifest"
for cid in by:
    sel = [r for r in rows if r["clip_id"] == cid]
    side = [max(int(r["bbox_w"]), int(r["bbox_h"])) for r in sel]
    print(f"{cid}: n={len(sel)} long-side median {np.median(side):.0f}px "
          f"min {min(side)} max {max(side)}")
    m = np.asarray(Image.open(f"footage/eval_corpus/{sel[0]['mask_path']}")) > 0
    assert m.any(), "first mask is empty"
EOF
```

Then eyeball a contact sheet of mask contours over frames — **join on `frame`, not on list position**:

```bash
uv run python - <<'EOF'
import sys, csv; sys.path.insert(0, "src")
import numpy as np
from PIL import Image, ImageDraw
from hdc_det.framesource import frames_from_video
for cid in ("t72_range_a20s", "t72_range_b20s"):
    rows = [r for r in csv.DictReader(open("footage/eval_corpus/manifest.csv"))
            if r["clip_id"] == cid]
    frames = {i: f for i, f in frames_from_video(
        f"footage/clips/real/{cid}.mp4", fps=6.0, max_long_side=1024)}
    tiles = []
    for r in rows[::max(1, len(rows) // 12)][:12]:
        fr = frames[int(r["frame"])]
        m = np.asarray(Image.open(f"footage/eval_corpus/{r['mask_path']}")) > 0
        im = Image.fromarray(fr.astype(np.uint8)).convert("RGB")
        ov = Image.new("RGB", im.size, (255, 0, 0))
        im = Image.composite(ov, im, Image.fromarray((m * 120).astype(np.uint8)))
        tiles.append(im.resize((341, 192), Image.LANCZOS))
    c = Image.new("RGB", (341 * 4, 192 * 3))
    for k, t in enumerate(tiles):
        c.paste(t, ((k % 4) * 341, (k // 4) * 192))
    c.save(f"/tmp/verify_{cid}.png")
    print(f"/tmp/verify_{cid}.png")
EOF
```

Open both. **If the mask is not on the tank in most tiles, stop and re-pick the seed box** — every downstream number depends on this.

- [ ] **Step 7: Register the clips in the footage README**

Add to the `clips/real/` table row in `footage/README.md`:

```markdown
| `clips/real/` | real T-72, pier site 2025-03-05 (session 1) | `t72_pier_close20s.mp4`, `t72_pier_drive20s.mp4` |
| `clips/real/` | real T-72, range/track site 2025-03-06 (session 2, independent) | `t72_range_a20s.mp4` (large oblique), `t72_range_b20s.mp4` (small top-down) |
```

And under the standard-seed-boxes list:

```markdown
- `t72_range_a20s.mp4`: `--seed-frame 0 --seed-box $A_X1 $A_Y1 $A_X2 $A_Y2`
- `t72_range_b20s.mp4`: `--seed-frame 0 --seed-box $B_X1 $B_Y1 $B_X2 $B_Y2`
- source: `clips/source/DJI_20250306125650_0002_W.MP4` (161 s, 1920x1080, 30 fps)
```

Replace the `$` placeholders with the actual numbers recorded in Step 4.

- [ ] **Step 8: Commit**

`footage/` is gitignored, so only the README change is tracked.

```bash
git add footage/README.md
git commit -m "docs: register t72_range 20s windows (2025-03-06, second T-72 site)"
```

---

### Task 2: Bank-independent barrel-tip extractor

**Files:**
- Create: `tools/barrel_tip.py`
- Test: `tests/test_barrel_tip.py`

**Interfaces:**
- Consumes: `hdc_det.partpoints.canon_geometry`, `canonical_image`, `from_canonical` (pure mask geometry — reads no bank, pose, or annotation, so independence holds).
- Produces:
  - `thin_structure(canon_mask, radius=2) -> np.ndarray[bool]` — operates on a canonical 64×64 mask.
  - `barrel_tip(mask, radius=2, min_area=8) -> tuple[float, float] | None` — `(x, y)` in **image** pixel coordinates, `None` when no qualifying protrusion exists.

**Why extraction happens in the canonical frame:** a fixed-pixel opening is scale-dependent. At 1024 long-side a T-72's barrel is roughly 11 px thick, so `binary_opening(disk(2))` would leave it intact and every frame would wrongly report "no barrel". Normalising to the canonical 64×64 frame first makes the barrel ~2 px regardless of range, which is the regime the 2026-08-19 measurements validated. The tip is mapped back to image coordinates for the ground-truth record.

- [ ] **Step 1: Write the failing test**

Create `tests/test_barrel_tip.py`:

```python
import numpy as np

from barrel_tip import barrel_tip, thin_structure


def hull_with_barrel(h=120, w=200):
    """A tank-like hull with a thin gun barrel pointing right."""
    m = np.zeros((h, w), bool)
    m[40:80, 20:120] = True          # hull
    m[57:62, 120:190] = True         # barrel: 5 px thick, tip at x=189
    return m


def bare_hull(h=120, w=200):
    m = np.zeros((h, w), bool)
    m[40:80, 20:120] = True
    return m


def canon_of(mask):
    from hdc_det.partpoints import canon_geometry, canonical_image
    return np.asarray(canonical_image(mask, canon_geometry(mask))) > 127


class TestThinStructure:
    def test_isolates_the_barrel_not_the_hull(self):
        thin = thin_structure(canon_of(hull_with_barrel()))
        assert thin.any()
        # the thin part sits to the right of the hull's canonical centre
        ys, xs = np.nonzero(thin)
        assert xs.mean() > 32

    def test_bare_hull_has_almost_no_thin_structure(self):
        assert thin_structure(canon_of(bare_hull())).sum() < 8


class TestBarrelTip:
    def test_finds_the_far_end_of_the_barrel(self):
        x, y = barrel_tip(hull_with_barrel())
        # canonical round-trip quantises to ~3 image px at this scale
        assert 183 <= x <= 193
        assert 52 <= y <= 67

    def test_bare_hull_has_no_tip(self):
        assert barrel_tip(bare_hull()) is None

    def test_empty_mask_has_no_tip(self):
        assert barrel_tip(np.zeros((20, 20), bool)) is None

    def test_speck_is_rejected_by_min_area(self):
        m = bare_hull()
        m[10:12, 10:12] = True                        # 4 px speck, not a barrel
        assert barrel_tip(m, min_area=8) is None

    def test_tip_is_scale_invariant(self):
        """A fixed-pixel opening would fail this; canonical extraction must not."""
        big = np.zeros((480, 800), bool)
        big[160:320, 80:480] = True                   # hull, 4x the fixture
        big[228:248, 480:760] = True                  # barrel, 20 px thick
        x, y = barrel_tip(big)
        assert x > 700, "barrel not found at 4x scale"

    def test_tip_is_independent_of_translation(self):
        a = barrel_tip(hull_with_barrel())
        b = barrel_tip(np.roll(hull_with_barrel(), 7, axis=1))
        assert abs((b[0] - a[0]) - 7) <= 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_barrel_tip.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'barrel_tip'`

- [ ] **Step 3: Write the implementation**

Create `tools/barrel_tip.py`:

```python
"""Bank-independent barrel-tip extraction from a silhouette.

Ground truth for the part-point benchmark must not come from the bank, the
winning pose, or the annotation sidecar -- otherwise the benchmark grades the
overlay against itself. This derives the tip from the mask alone: the gun
barrel is the silhouette's thin protrusion, and its tip is the point of that
protrusion furthest from the hull's centre of mass.

Extraction runs in the canonical 64x64 frame. A fixed-pixel opening would be
scale-dependent: at 1024 long-side a T-72 barrel is ~11 px thick and a 2 px
opening leaves it intact, so every frame would wrongly report "no barrel".
Normalising first makes the barrel ~2 px at any range -- the regime the
2026-08-19 measurements validated -- and the tip is mapped back to image
coordinates afterwards.

Known bias: this can only find a tip where segmentation kept the barrel.
Frames where the mask lost it are exactly the hard cases, and they are absent
from the positive ground-truth set by construction. Callers must record that.
"""
import numpy as np
from scipy import ndimage as ndi

from hdc_det.partpoints import canon_geometry, canonical_image, from_canonical


def _disk(radius):
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return x * x + y * y <= radius * radius


def thin_structure(canon_mask, radius=2):
    """The part of a CANONICAL mask carried by structures thinner than ~2*radius."""
    canon_mask = np.asarray(canon_mask, dtype=bool)
    if not canon_mask.any():
        return np.zeros_like(canon_mask)
    return canon_mask & ~ndi.binary_opening(canon_mask, structure=_disk(radius))


def barrel_tip(mask, radius=2, min_area=8):
    """(x, y) of the barrel tip in IMAGE coordinates, or None.

    None is the honest answer for a silhouette that lost its barrel; callers
    record it as `barrel_visible: false` rather than dropping the frame.
    """
    mask = np.asarray(mask, dtype=bool)
    geometry = canon_geometry(mask)
    if geometry is None:
        return None
    canon = np.asarray(canonical_image(mask, geometry)) > 127
    hull = ndi.binary_opening(canon, structure=_disk(radius))
    if not hull.any():
        return None
    labels, count = ndi.label(canon & ~hull)
    if count == 0:
        return None
    sizes = np.bincount(labels.ravel())[1:]
    best = int(np.argmax(sizes)) + 1
    if sizes[best - 1] < min_area:
        return None
    ys, xs = np.nonzero(labels == best)
    cy, cx = ndi.center_of_mass(hull)
    far = int(np.argmax((xs - cx) ** 2 + (ys - cy) ** 2))
    return from_canonical((float(xs[far]), float(ys[far])), geometry)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run python -m pytest tests/test_barrel_tip.py -v`
Expected: PASS, 7 tests

- [ ] **Step 5: Commit**

```bash
git add tools/barrel_tip.py tests/test_barrel_tip.py
git commit -m "feat: bank-independent barrel-tip extraction for keypoint ground truth"
```

---

### Task 3: Ground-truth tool

**Files:**
- Create: `tools/label_barrel_gt.py`
- Create (output): `data/annotations/gt/<clip_id>.barrel.json`, `data/annotations/gt/<clip_id>.sheet.png`

**Interfaces:**
- Consumes: `barrel_tip.barrel_tip`, the corpus manifest from Task 1.
- Produces: GT JSON with `{"schema_version": 1, "clip_id", "method", "radius", "bias_note", "frames": [{"frame": int, "mask_path": str, "barrel_visible": bool, "tip": [x, y] | null, "accepted": bool}]}`. Task 4 reads only frames where `barrel_visible and accepted`.

- [ ] **Step 1: Write the implementation**

Create `tools/label_barrel_gt.py`:

```python
"""Propose barrel-tip ground truth on a frozen-mask clip, for human review.

Reads masks that tools/build_eval_corpus.py already froze, so nothing is
re-propagated and the ground truth is stable across runs.

Run:
    uv run python tools/label_barrel_gt.py --clip-id t72_range_a20s
    # review data/annotations/gt/t72_range_a20s.sheet.png, then:
    uv run python tools/label_barrel_gt.py --clip-id t72_range_a20s --reject 3,7,12
"""
import argparse
import csv
import json
import os

import numpy as np
from PIL import Image, ImageDraw

from barrel_tip import barrel_tip

BIAS_NOTE = (
    "Tips are derived from the mask's own thin structure, so a tip exists only "
    "where segmentation kept the barrel. Frames that lost it are recorded with "
    "barrel_visible=false and cannot be graded. Any accuracy computed from this "
    "set is an OPTIMISTIC bound. Closing the gap needs hand-labelled tips. "
    "This GT is also unusable for grading a geometry-driven placement method, "
    "which would share this extraction."
)
CORPUS = "footage/eval_corpus"
OUT_DIR = "data/annotations/gt"


def load_rows(clip_id):
    with open(os.path.join(CORPUS, "manifest.csv"), newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["clip_id"] == clip_id]
    if not rows:
        raise SystemExit(f"no manifest rows for clip_id {clip_id!r}")
    return sorted(rows, key=lambda r: int(r["frame"]))


def propose(clip_id, radius, min_area):
    frames = []
    for row in load_rows(clip_id):
        mask = np.asarray(Image.open(os.path.join(CORPUS, row["mask_path"]))) > 0
        tip = barrel_tip(mask, radius=radius, min_area=min_area)
        frames.append({"frame": int(row["frame"]), "mask_path": row["mask_path"],
                       "barrel_visible": tip is not None,
                       "tip": None if tip is None else [round(tip[0], 1),
                                                        round(tip[1], 1)],
                       "accepted": tip is not None})
    return frames


def render_sheet(clip_id, frames, path, cols=6):
    shown = [f for f in frames if f["barrel_visible"]]
    if not shown:
        print("no barrel-visible frames; sheet not written")
        return
    tiles = []
    for i, rec in enumerate(shown):
        mask = np.asarray(Image.open(os.path.join(CORPUS, rec["mask_path"]))) > 0
        ys, xs = np.nonzero(mask)
        pad = 30
        box = (max(0, xs.min() - pad), max(0, ys.min() - pad),
               min(mask.shape[1], xs.max() + pad), min(mask.shape[0], ys.max() + pad))
        im = Image.fromarray((mask * 255).astype(np.uint8)).convert("RGB").crop(box)
        d = ImageDraw.Draw(im)
        x, y = rec["tip"][0] - box[0], rec["tip"][1] - box[1]
        d.line([(x - 9, y), (x + 9, y)], fill=(255, 0, 0), width=2)
        d.line([(x, y - 9), (x, y + 9)], fill=(255, 0, 0), width=2)
        im = im.resize((240, 180), Image.NEAREST)
        ImageDraw.Draw(im).text((4, 4), f"#{i} f{rec['frame']}", fill=(255, 255, 0))
        tiles.append(im)
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (240 * cols, 180 * rows), (0, 0, 0))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 240, (i // cols) * 180))
    sheet.save(path)
    print(f"sheet -> {path}  ({len(tiles)} proposals, index #N is the --reject key)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip-id", required=True)
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--min-area", type=int, default=8)
    ap.add_argument("--reject", default="",
                    help="comma-separated sheet indices (#N) to mark accepted=false")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"{args.clip_id}.barrel.json")

    if args.reject and os.path.exists(out):
        payload = json.load(open(out))
        shown = [f for f in payload["frames"] if f["barrel_visible"]]
        for token in args.reject.split(","):
            token = token.strip()
            if token:
                shown[int(token)]["accepted"] = False
    else:
        payload = {"schema_version": 1, "clip_id": args.clip_id,
                   "method": "thin_structure_far_endpoint", "radius": args.radius,
                   "min_area": args.min_area, "bias_note": BIAS_NOTE,
                   "frames": propose(args.clip_id, args.radius, args.min_area)}
        render_sheet(args.clip_id, payload["frames"],
                     os.path.join(OUT_DIR, f"{args.clip_id}.sheet.png"))

    with open(out, "w") as fh:
        json.dump(payload, fh, indent=1)
    n = sum(1 for f in payload["frames"] if f["barrel_visible"] and f["accepted"])
    total = len(payload["frames"])
    print(f"{out}: {n} accepted GT tips / {total} frames "
          f"({n / max(total, 1):.0%} coverage)")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Generate proposals for both clips**

```bash
uv run python tools/label_barrel_gt.py --clip-id t72_range_a20s
uv run python tools/label_barrel_gt.py --clip-id t72_range_b20s
```

- [ ] **Step 3: Review the sheets and reject bad proposals**

Open `data/annotations/gt/t72_range_a20s.sheet.png` and `..._b20s.sheet.png`. A proposal is **bad** when the crosshair sits on something that is not the gun muzzle — an antenna, a tow cable, a mask spur, or the hull edge. Note the `#N` indices and reject them:

```bash
uv run python tools/label_barrel_gt.py --clip-id t72_range_a20s --reject 3,7,12
uv run python tools/label_barrel_gt.py --clip-id t72_range_b20s --reject 1,5
```

Use the actual bad indices. If none are bad, skip the reject call.

- [ ] **Step 4: Confirm enough GT survived**

```bash
uv run python - <<'EOF'
import json
total = 0
for cid in ("t72_range_a20s", "t72_range_b20s"):
    d = json.load(open(f"data/annotations/gt/{cid}.barrel.json"))
    n = sum(1 for f in d["frames"] if f["barrel_visible"] and f["accepted"])
    print(f"{cid}: {n} accepted / {len(d['frames'])} frames")
    total += n
print("total accepted GT tips:", total)
assert total >= 20, "too few GT tips to support a median; widen the windows"
EOF
```

- [ ] **Step 5: Commit**

```bash
git add tools/label_barrel_gt.py data/annotations/gt/
git commit -m "feat: bank-independent barrel-tip ground truth for the t72_range windows"
```

---

### Task 4: The real-footage placement benchmark

**Files:**
- Create: `tools/eval_partpoints_real.py`
- Create (output): `footage/runs/t72_keypoint_real/REPORT.md`, `footage/runs/t72_keypoint_real/report.json`

**Interfaces:**
- Consumes: GT JSON from Task 3, corpus masks from Task 1, `hdc_det.partpoints.place`, `hdc_det.hdc.Bank`.
- Produces: `report.json` with per-frame rows `{clip_id, frame, score, pose, pose_confidence, blocked, gate, error_px, long_side}` and aggregate blocks keyed `known` / `estimated`. Task 6 re-runs this same tool for the after-number.

- [ ] **Step 1: Write the implementation**

Create `tools/eval_partpoints_real.py`:

```python
"""First real-footage benchmark for part-point placement.

Grades the annotation-driven barrel point against bank-independent ground
truth, split by the winning memory's pose provenance. The split is the point:
render memories carry a mesh pose (`known`), real memories inherited theirs
from a render match (`estimated`). If `estimated` frames are NOT worse, the
pose-provenance diagnosis is wrong and must be rewritten.

Reads frozen corpus masks only -- SAM2 on MPS is not run-to-run deterministic.

Run:
    uv run python tools/eval_partpoints_real.py \
        --bank data/banks/t72_v1.npz --clip-id t72_range_a20s t72_range_b20s
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

from hdc_det.hdc import Bank
from hdc_det import partpoints

CORPUS = "footage/eval_corpus"
OUT_DIR = "footage/runs/t72_keypoint_real"


def provenance(bank, index):
    meta = getattr(bank, "metadata", None)
    if not isinstance(meta, dict) or "pose_confidence" not in meta or index is None:
        return "unknown"
    return str(meta["pose_confidence"][index])


def tip_of(placed):
    if not placed or placed.get("blocked") or not placed.get("points"):
        return None
    for point in placed["points"]:
        if point["name"] == "barrel_tip":
            return point["x"], point["y"]
    return None


def evaluate(bank, annotation, clip_ids, display_pose=False):
    rows = []
    for clip_id in clip_ids:
        gt = json.load(open(f"data/annotations/gt/{clip_id}.barrel.json"))
        for rec in gt["frames"]:
            if not (rec["barrel_visible"] and rec["accepted"]):
                continue
            mask = np.asarray(
                Image.open(os.path.join(CORPUS, rec["mask_path"]))) > 0
            query = bank.query_with_index(mask)
            if query is None:
                continue
            score, _verdict, pose, index = query
            source = "top1"
            if display_pose:
                dpose, source = partpoints.display_pose(
                    bank, mask, fallback_pose=pose)
                if dpose is not None:
                    pose = dpose
            placed = partpoints.place_safe(mask, pose, annotation)
            tip = tip_of(placed)
            gx, gy = rec["tip"]
            ys, xs = np.nonzero(mask)
            rows.append({
                "clip_id": clip_id, "frame": rec["frame"],
                "score": round(float(score), 4),
                "pose": [float(p) for p in pose],
                "pose_confidence": provenance(bank, index),
                "pose_source": source,
                "blocked": bool(placed and placed.get("blocked")),
                "gate": None if not placed else placed.get("gate"),
                "error_px": None if tip is None else round(
                    float(np.hypot(tip[0] - gx, tip[1] - gy)), 2),
                "long_side": int(max(xs.max() - xs.min(), ys.max() - ys.min()) + 1),
            })
    return rows


def summarise(rows, label):
    graded = [r for r in rows if r["error_px"] is not None]
    out = {"label": label, "frames": len(rows), "graded": len(graded),
           "blocked_rate": round(np.mean([r["blocked"] for r in rows]), 3)
           if rows else None}
    if graded:
        err = np.array([r["error_px"] for r in graded])
        out.update(median_px=round(float(np.median(err)), 2),
                   p90_px=round(float(np.percentile(err, 90)), 2),
                   within_10px=round(float(np.mean(err <= 10)), 3))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", default="data/banks/t72_v1.npz")
    ap.add_argument("--clip-id", nargs="+", required=True)
    ap.add_argument("--display-pose", action="store_true",
                    help="use partpoints.display_pose (Task 6) instead of top-1")
    args = ap.parse_args()

    bank = Bank.load(args.bank)
    annotation = partpoints.load_annotation(
        partpoints.annotation_path_for_bank(args.bank))
    if annotation is None:
        raise SystemExit(f"no annotation sidecar for {args.bank}")

    rows = evaluate(bank, annotation, args.clip_id, display_pose=args.display_pose)
    blocks = [summarise(rows, "all")]
    for conf in ("known", "estimated"):
        sel = [r for r in rows if r["pose_confidence"] == conf]
        if sel:
            blocks.append(summarise(sel, f"pose_confidence={conf}"))
    if rows:
        sides = np.array([r["long_side"] for r in rows])
        cut = float(np.median(sides))
        blocks.append(summarise([r for r in rows if r["long_side"] < cut],
                                f"target < {cut:.0f}px"))
        blocks.append(summarise([r for r in rows if r["long_side"] >= cut],
                                f"target >= {cut:.0f}px"))

    os.makedirs(OUT_DIR, exist_ok=True)
    tag = "display_pose" if args.display_pose else "top1"
    with open(os.path.join(OUT_DIR, f"report_{tag}.json"), "w") as fh:
        json.dump({"bank": args.bank, "clips": args.clip_id,
                   "mode": tag, "summary": blocks, "rows": rows}, fh, indent=1)

    lines = [f"# Real-footage part-point placement ({tag})", "",
             f"bank `{args.bank}`, clips {', '.join(args.clip_id)}", "",
             "| slice | frames | graded | blocked | median px | p90 px | <=10px |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for b in blocks:
        lines.append(
            f"| {b['label']} | {b['frames']} | {b['graded']} | "
            f"{b['blocked_rate']} | {b.get('median_px', '-')} | "
            f"{b.get('p90_px', '-')} | {b.get('within_10px', '-')} |")
    lines += ["", "GT is bank-independent (mask thin structure) and OPTIMISTIC: "
              "frames whose mask lost the barrel cannot be graded."]
    with open(os.path.join(OUT_DIR, f"REPORT_{tag}.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the benchmark**

```bash
uv run python tools/eval_partpoints_real.py \
  --bank data/banks/t72_v1.npz --clip-id t72_range_a20s t72_range_b20s
```

- [ ] **Step 3: Read the provenance split — this is the decision gate**

Compare the `pose_confidence=known` and `pose_confidence=estimated` rows.

- **`estimated` materially worse than `known`** (higher median / lower `<=10px`) → the diagnosis holds. Proceed to Task 6.
- **`estimated` no worse than `known`** → the diagnosis is wrong. **Do not build Task 6.** Stop, write the finding into `footage/runs/t72_keypoint_real/REPORT_top1.md`, and report back — the real cause is something else and needs a new investigation.
- **Too few `known` rows to compare** (fewer than 8) → the split is not decidable on this footage. Say so explicitly rather than proceeding on a hunch.

- [ ] **Step 4: Commit**

```bash
git add tools/eval_partpoints_real.py
git commit -m "feat: real-footage part-point placement benchmark, split by pose provenance"
```

---

### Task 5: `display_pose` — render-restricted display pose

**Only build this task if Task 4 Step 3 confirmed the provenance split.**

**Files:**
- Modify: `src/hdc_det/partpoints.py`
- Test: `tests/test_partpoints.py` (append a new class; do not edit existing tests)

**Interfaces:**
- Consumes: `Bank.score_vector(mask) -> np.ndarray`, `Bank.poses`, `Bank.metadata["pose_confidence"]`.
- Produces: `display_pose(bank, mask, fallback_pose=None) -> (pose_tuple_or_None, source)` with `source` in `{"render_query", "top1_fallback", "none"}`; and module constant `STRICT_POSE` from `HDC_PART_STRICT_POSE`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_partpoints.py`:

```python
class FakeMixedBank:
    """2 render rows (known pose) + 2 real rows (estimated pose)."""

    poses = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0],
                      [60.0, 0.0, 0.0], [90.0, 0.0, 0.0]])
    metadata = {"pose_confidence": ["known", "known", "estimated", "estimated"]}

    def score_vector(self, mask):
        # the real row wins outright; the best render row is index 1
        return np.array([0.10, 0.40, 0.99, 0.20])


class FakeRealOnlyBank:
    poses = np.array([[10.0, 0.0, 0.0]])
    metadata = {"pose_confidence": ["estimated"]}

    def score_vector(self, mask):
        return np.array([0.9])


class TestDisplayPose:
    def test_prefers_the_best_known_pose_row(self):
        pose, source = partpoints.display_pose(FakeMixedBank(), bar_mask())
        assert source == "render_query"
        assert tuple(pose) == (30.0, 0.0, 0.0)      # NOT the winning real row

    def test_falls_back_when_no_known_rows_exist(self):
        pose, source = partpoints.display_pose(
            FakeRealOnlyBank(), bar_mask(), fallback_pose=(7.0, 0.0, 0.0))
        assert source == "top1_fallback"
        assert tuple(pose) == (7.0, 0.0, 0.0)

    def test_bank_without_metadata_falls_back(self):
        class Bare:
            pass
        pose, source = partpoints.display_pose(
            Bare(), bar_mask(), fallback_pose=(1.0, 2.0, 3.0))
        assert source == "top1_fallback"
        assert tuple(pose) == (1.0, 2.0, 3.0)

    def test_empty_mask_places_nothing(self):
        pose, source = partpoints.display_pose(
            FakeMixedBank(), np.zeros((8, 8), bool), fallback_pose=(1.0, 2.0, 3.0))
        assert pose is None and source == "none"

    def test_strict_mode_refuses_a_fallback(self, monkeypatch):
        monkeypatch.setattr(partpoints, "STRICT_POSE", True)
        pose, source = partpoints.display_pose(
            FakeRealOnlyBank(), bar_mask(), fallback_pose=(7.0, 0.0, 0.0))
        assert pose is None and source == "none"

    def test_never_raises_on_a_broken_bank(self):
        class Exploding:
            metadata = {"pose_confidence": ["known"]}
            poses = np.array([[0.0, 0.0, 0.0]])

            def score_vector(self, mask):
                raise RuntimeError("boom")

        pose, source = partpoints.display_pose(
            Exploding(), bar_mask(), fallback_pose=(4.0, 0.0, 0.0))
        assert source == "top1_fallback" and tuple(pose) == (4.0, 0.0, 0.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_partpoints.py::TestDisplayPose -v`
Expected: FAIL with `AttributeError: module 'hdc_det.partpoints' has no attribute 'display_pose'`

- [ ] **Step 3: Write the implementation**

In `src/hdc_det/partpoints.py`, change the hdc import line to:

```python
from hdc_det.hdc import CANON, normalize_mask
```

Add next to the `GATE` constant:

```python
# Refuse to draw at all unless the pose is first-hand (mesh-derived). Off by
# default: it is correct but collapses coverage to the frames where a render
# memory wins, which is a minority of real footage.
STRICT_POSE = str(os.environ.get("HDC_PART_STRICT_POSE", "0")).strip().lower() \
    in ("1", "true", "on", "yes")

_POSE_ROWS = {}
```

Add at the end of the module:

```python
def known_pose_rows(bank):
    """Row indices whose pose is first-hand, or None. Cached per bank object.

    Render memories are baked from a mesh at a commanded pose
    (`pose_confidence == "known"`). Real memories inherited their pose from
    whichever render they best matched (`"estimated"`), so placing annotation
    through one compounds a guess with a guess.
    """
    key = id(bank)
    if key in _POSE_ROWS:
        return _POSE_ROWS[key]
    rows = None
    meta = getattr(bank, "metadata", None)
    if isinstance(meta, dict) and "pose_confidence" in meta:
        conf = np.asarray([str(v) for v in meta["pose_confidence"]])
        found = np.nonzero(conf == "known")[0]
        if found.size:
            rows = found
    _POSE_ROWS[key] = rows
    return rows


def display_pose(bank, mask, fallback_pose=None):
    """(pose, source) for DRAWING points. Never raises, never affects a verdict.

    The verdict keeps using the bank-wide top-1. This runs a second,
    render-restricted argmax so a dot is drawn from a mesh pose rather than an
    inherited one. `source` is recorded so an operator can see which it was.
    """
    try:
        if normalize_mask(mask) is None:
            return None, "none"
        rows = known_pose_rows(bank)
        if rows is not None:
            scores = np.asarray(bank.score_vector(mask), dtype=float).ravel()
            if scores.size > int(rows.max()):
                best = int(rows[int(np.argmax(scores[rows]))])
                return tuple(float(v) for v in bank.poses[best]), "render_query"
    except Exception:                                    # pragma: no cover
        pass
    if fallback_pose is None or STRICT_POSE:
        return None, "none"
    return tuple(float(v) for v in fallback_pose), "top1_fallback"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run python -m pytest tests/test_partpoints.py -v`
Expected: PASS, all existing tests plus 6 new ones

- [ ] **Step 5: Commit**

```bash
git add src/hdc_det/partpoints.py tests/test_partpoints.py
git commit -m "feat: render-restricted display pose for the part-point overlay"
```

---

### Task 6: Wire `display_pose` into the runtime and re-measure

**Only build this task if Task 4 Step 3 confirmed the provenance split.**

**Files:**
- Modify: `src/hdc_det/pipeline.py:261-269`
- Test: `tests/test_partpoints_isolation.py` (run unchanged — do NOT edit)

**Interfaces:**
- Consumes: `partpoints.display_pose` from Task 5.
- Produces: `rec["part_points"]["pose_source"]` (str) and `rec["part_points"]["display_pose"]` (list[float] or None) on every placed record.

- [ ] **Step 1: Modify the call site**

In `src/hdc_det/pipeline.py`, change the import on line 27 to:

```python
from hdc_det.partpoints import display_pose, place_safe as place_part_points
```

Replace lines 261-269 with:

```python
                # Display-only explainer, computed after the verdict is fixed:
                # where the winning memory places the airframe's features on
                # this silhouette. Never read back into any decision.
                #
                # The pose used for DRAWING is resolved separately from the
                # pose that identified the target: real memories carry an
                # inherited (`estimated`) pose, so placing annotation through
                # one compounds a guess. rec["pose"] above is untouched.
                if part_annotation is not None:
                    draw_pose, pose_source = display_pose(
                        bank, match_mask, fallback_pose=pose
                    )
                    placed = place_part_points(
                        match_mask, draw_pose, part_annotation
                    )
                    if placed is not None:
                        placed["pose_source"] = pose_source
                        placed["display_pose"] = (
                            None if draw_pose is None
                            else [round(float(p), 1) for p in draw_pose]
                        )
                        rec["part_points"] = placed
```

- [ ] **Step 2: Run the isolation test unchanged**

Run: `uv run python -m pytest tests/test_partpoints_isolation.py -v`
Expected: PASS, 4 tests. `FakeBank` has no `metadata`, so `display_pose` falls back to the top-1 pose and points are still placed — `test_the_overlay_actually_engaged` must still pass.

If it fails, the fallback path is wrong. Fix `display_pose`, not the test.

- [ ] **Step 3: Run the whole suite**

Run: `uv run python -m pytest`
Expected: PASS, no regressions.

- [ ] **Step 4: Re-measure and compare**

```bash
uv run python tools/eval_partpoints_real.py \
  --bank data/banks/t72_v1.npz --clip-id t72_range_a20s t72_range_b20s \
  --display-pose
```

Compare `footage/runs/t72_keypoint_real/REPORT_top1.md` against `REPORT_display_pose.md`. The change is justified only if median error falls and `<=10px` rises. **If it does not improve, revert Task 6 and report that** — a render-restricted pose is still a silhouette-derived estimate, and it is legitimate for it not to help.

- [ ] **Step 5: Write the campaign report**

Create `footage/runs/t72_keypoint_real/REPORT.md` summarising: the two clips and why they matter (second independent T-72 site), the GT method and its stated optimistic bias, the before/after table, the provenance split, and an explicit statement of what is NOT established (two sites, one tank, GT blind to mask-failure frames).

- [ ] **Step 6: Commit**

```bash
git add src/hdc_det/pipeline.py footage/runs/t72_keypoint_real/
git commit -m "feat: draw part points from a first-hand pose; real-footage benchmark"
```

---

### Task 7: Record the outcome in CLAUDE.md

**Files:**
- Modify: `CLAUDE.md` (the feature-point overlay invariant)

- [ ] **Step 1: Update the invariant**

In the `Feature-point overlay` bullet under **Design Invariants**, append:

```markdown
  Placement pose is resolved SEPARATELY from the identification match
  (`partpoints.display_pose`, 2026-08-19): the verdict uses the bank-wide
  top-1, but points are drawn from the best `pose_confidence == "known"`
  (render) row, because real memories carry an inherited pose and win 88% of
  real frames. `pose_source` is recorded per record; `HDC_PART_STRICT_POSE=1`
  refuses to draw on a fallback pose. Real-footage accuracy is measured in
  `footage/runs/t72_keypoint_real/` against bank-independent ground truth --
  the 0.83 px figure is render-to-render and does NOT hold on real masks.
```

- [ ] **Step 2: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: record display-pose separation and the real-footage placement benchmark"
```

---

## Self-Review

**Spec coverage:** Component 1 (staging) → Task 1. Component 2 (GT tool) → Tasks 2-3. Component 3 (benchmark) → Task 4. Component 4 (render-restricted display pose) → Tasks 5-6. Testing section → Tasks 2, 5, 6. Risks: optimistic GT recorded in `BIAS_NOTE` (Task 3) and both reports; frozen masks enforced by reading the corpus (Tasks 3-4); native-index joins used in Task 1 Step 6; thin evidence base stated in Task 6 Step 5. The spec's "future work: geometry places, bank labels" is deliberately not built, and the circularity that blocks it is recorded in `BIAS_NOTE`.

**Placeholder scan:** `$START_A`, `$START_B`, `$A_X1…` and the `--reject` indices are values a human reads off footage in the step that produces them, not deferred work. Every code block is complete.

**Type consistency:** `barrel_tip(mask, radius, min_area) -> (x, y) | None` is used identically in Tasks 2-3. `display_pose(bank, mask, fallback_pose) -> (pose, source)` matches across Tasks 4, 5, 6. GT JSON keys (`barrel_visible`, `accepted`, `tip`, `frame`, `mask_path`) match between the writer (Task 3) and the reader (Task 4). `partpoints.place_safe` keeps its existing `(mask, pose, annotation, parts, gate)` signature throughout.
