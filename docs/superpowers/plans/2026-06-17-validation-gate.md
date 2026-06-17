# Validation Gate Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a report-only validation/calibration harness that runs the live SAM→encode→bank path over labeled data, keeps the scores, and reports target/distractor separation, recommended thresholds, and a systematic false-positive list — with a dataset seam that real imagery plugs into later.

**Architecture:** A shared, torch-free measurement core (`evalcore.score_segments`) assigns each SAM segment to a labeled region and scores it via an injected score function; a thin `score_frame` wrapper runs SAM. Pure metric helpers (`metrics.py`) turn the per-frame results into AUC / recall / FPR / recommended thresholds. A dataset layer (`dataset.py`) yields `LabeledFrame`s from either the synthetic `SCENES` roster or a real image dir + `labels.json`. `validate.py` orchestrates and writes the report. The raw score gets one definition via `Bank.score`/`Bank._score_and_index` in `hdc.py`, which every existing raw-score site routes through.

**Tech Stack:** Python 3.12 (arm64), numpy ≥2, matplotlib ≥3.9, Pillow, segment-anything + torch (runtime only, never imported at module top level in pure code), pytest. Managed by uv.

**Spec:** `docs/superpowers/specs/2026-06-17-validation-gate-design.md`

## Global Constraints

- Run everything with `uv run python <script>` and tests with `uv run python -m pytest`. Never use system/Homebrew Python (x86_64/Rosetta issues).
- Frozen encoder invariants — do NOT change `SEED=7`, `GAMMA=2.0`, `DIM=10_240`, `CANON=64`, `STRICT_THRESHOLD=0.78`, `LOOSE_THRESHOLD=0.48` in `hdc.py`. The new `Bank.score`/`_score_and_index` add NO new constants and NO threshold logic.
- `normalize_mask` stays bit-identical across all paths — call it, never reimplement it.
- Matching is shape-only — add no color/texture/background signal.
- Pure modules (`evalcore.score_segments`, `metrics.py`, `dataset.parse_labels`) must have NO top-level `torch` or `segment_anything` import — those imports stay local to functions (mirrors `make_demo_scenes.py:249-257`). This keeps `tests/` runnable without models.
- Authority is report-only: `validate.py` never edits `hdc.py` or writes thresholds into code.
- `renders/` and `bank.npz` and `checkpoints/sam_vit_b_01ec64.pth` may be absent on a fresh checkout (`renders/` is gitignored). Tests that need them use the `needs_renders` / equivalent skip guards; the synthetic end-to-end run is a local integration step, not a CI unit test.
- Fixed SAM generator constants `points_per_side=32`, `min_mask_region_area=0` are wrapper constants, not policy. Only `pred_iou` / `stability` are policy and travel on the frame.

---

### Task 1: `Bank.score` + `Bank._score_and_index` in `hdc.py`

**Files:**
- Modify: `hdc.py:72-88` (the `Bank.query` method)
- Test: `tests/test_hdc_score.py`

**Interfaces:**
- Consumes: existing `Bank.M`, `Bank.poses`, `Bank.encoder`, `normalize_mask`.
- Produces:
  - `Bank._score_and_index(mask) -> tuple[float, int] | None` — normalize→encode→argmax; `None` for empty/degenerate mask.
  - `Bank.score(mask) -> float | None` — the raw best score (no thresholds).
  - `Bank.query(mask) -> tuple[float, str, tuple] | None` — unchanged observable behavior (score, verdict, best_pose).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_hdc_score.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from hdc import Bank, RFFEncoder, normalize_mask, STRICT_THRESHOLD


def _tiny_bank():
    # small encoder for speed; seed is irrelevant to the equivalence test
    enc = RFFEncoder(dim=128, seed=7)
    masks = [np.zeros((20, 20), bool), np.zeros((20, 20), bool)]
    masks[0][2:18, 8:12] = True          # a thin vertical bar
    masks[1][8:12, 2:18] = True          # a thin horizontal bar
    rows = np.stack([enc.encode(normalize_mask(m))[0] for m in masks])
    poses = np.array([[0, -90, 0], [90, 0, 0]])
    return Bank(rows, poses, enc), masks


def test_score_matches_legacy_expression():
    bank, masks = _tiny_bank()
    q = masks[0]
    legacy = float((bank.M @ bank.encoder.encode(normalize_mask(q))[0]).max())
    assert bank.score(q) == legacy


def test_query_score_equals_score_and_pose_from_argmax():
    bank, masks = _tiny_bank()
    q = masks[1]
    score, verdict, pose = bank.query(q)
    assert score == bank.score(q)
    si = bank._score_and_index(q)
    assert si is not None and pose == tuple(bank.poses[si[1]])


def test_empty_mask_returns_none():
    bank, _ = _tiny_bank()
    empty = np.zeros((20, 20), bool)
    assert bank._score_and_index(empty) is None
    assert bank.score(empty) is None
    assert bank.query(empty) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_hdc_score.py -v`
Expected: FAIL — `AttributeError: 'Bank' object has no attribute 'score'`.

- [ ] **Step 3: Refactor `Bank.query` and add the helpers**

Replace the body of `Bank.query` (`hdc.py:72-88`) with:

```python
    def _score_and_index(self, mask):
        """Binary mask -> (best_score, best_index) or None for empty mask.
        Single definition of the raw similarity score + its argmax."""
        v = normalize_mask(mask)
        if v is None:
            return None
        sims = self.M @ self.encoder.encode(v)[0]
        i = int(np.argmax(sims))
        return float(sims[i]), i

    def score(self, mask):
        """Raw best similarity score (no thresholds). None for empty mask."""
        r = self._score_and_index(mask)
        return None if r is None else r[0]

    def query(self, mask):
        """Binary mask -> (score, verdict, best_pose). Verdict per the
        strict/loose table; None for an empty mask."""
        r = self._score_and_index(mask)
        if r is None:
            return None
        score, i = r
        if score >= STRICT_THRESHOLD:
            verdict = "MATCH_STRICT"        # high confidence: airframe
        elif score >= LOOSE_THRESHOLD:
            verdict = "MATCH_LOOSE"         # drone-like: track & re-query
        else:
            verdict = "REJECT"
        return score, verdict, tuple(self.poses[i])
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run python -m pytest tests/test_hdc_score.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add hdc.py tests/test_hdc_score.py
git commit -m "feat: Bank.score + _score_and_index, one raw-score definition"
```

---

### Task 2: Pure measurement core `evalcore.py`

**Files:**
- Create: `evalcore.py`
- Test: `tests/test_evalcore.py`

**Interfaces:**
- Consumes: nothing from other new tasks (owns the geometry constants).
- Produces:
  - `MIN_AREA = 40`, `MAX_FRAC = 0.5`, `IOU_HIT = 0.30` (moved here from `make_demo_scenes.py:246`).
  - `bbox_iou(a, b) -> float` (moved here; IoU of two `(x, y, w, h)` boxes).
  - `assign_segment(seg_bbox, regions) -> tuple[str, int | None]` — `("target"|"distractor", idx)` or `("background", None)`.
  - `score_segments(segments, regions, score_fn, frame_area) -> list[dict]` where each dict is `{bbox, score, assigned, region_idx}`. PURE. `segments` is `list[{mask, bbox, area}]`; `score_fn(mask) -> float | None` (None → skip); `regions` is `list[{bbox, label, ...}]`.
  - `score_frame(labeled_frame, sam_model, bank) -> list[dict]` — thin SAM wrapper (SAM imported locally).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_evalcore.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from evalcore import bbox_iou, assign_segment, score_segments, MIN_AREA


def test_bbox_iou_basic():
    assert bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert bbox_iou((0, 0, 10, 10), (100, 100, 5, 5)) == 0.0


def test_assign_prefers_higher_iou_region():
    regions = [{"bbox": (0, 0, 10, 10), "label": "distractor"},
               {"bbox": (0, 0, 20, 20), "label": "target"}]
    # segment (0,0,18,18): higher IoU with the 20x20 target than the 10x10
    assert assign_segment((0, 0, 18, 18), regions) == ("target", 1)


def test_assign_containment_when_low_iou():
    # tiny segment fully inside a large region: low IoU but >=80% contained
    regions = [{"bbox": (0, 0, 100, 100), "label": "target"}]
    assert assign_segment((10, 10, 4, 4), regions) == ("target", 0)


def test_assign_background_when_no_region():
    regions = [{"bbox": (0, 0, 10, 10), "label": "target"}]
    assert assign_segment((500, 500, 5, 5), regions) == ("background", None)


def test_score_segments_filters_area_and_skips_none():
    regions = [{"bbox": (0, 0, 50, 50), "label": "target"}]
    segments = [
        {"mask": "big_target", "bbox": (0, 0, 40, 40), "area": 1600},
        {"mask": "too_small", "bbox": (0, 0, 3, 3), "area": MIN_AREA - 1},
        {"mask": "degenerate", "bbox": (0, 0, 30, 30), "area": 900},
        {"mask": "far_bg", "bbox": (900, 900, 20, 20), "area": 400},
    ]
    scores = {"big_target": 0.91, "degenerate": None, "far_bg": 0.10}
    out = score_segments(segments, regions, lambda m: scores[m],
                         frame_area=1000 * 1000)
    # too_small dropped by area gate; degenerate dropped by None score
    assert [o["bbox"] for o in out] == [(0, 0, 40, 40), (900, 900, 20, 20)]
    assert out[0] == {"bbox": (0, 0, 40, 40), "score": 0.91,
                      "assigned": "target", "region_idx": 0}
    assert out[1]["assigned"] == "background" and out[1]["region_idx"] is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_evalcore.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evalcore'`.

- [ ] **Step 3: Write `evalcore.py`**

```python
"""Shared per-frame measurement core for the demo gate and the validation gate.

`score_segments` is PURE (no torch/SAM import): it takes already-produced
segments plus an injected score function, so it is unit-testable without
loading models. `score_frame` is the thin wrapper that runs SAM.

Geometry constants and bbox_iou live here (the single home) so both this
module and make_demo_scenes share one definition without a circular import.
"""

# Segment filtering + assignment geometry (formerly in make_demo_scenes).
MIN_AREA, MAX_FRAC, IOU_HIT = 40, 0.5, 0.30


def bbox_iou(a, b):
    """IoU of two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def assign_segment(seg_bbox, regions):
    """Assign a segment bbox to the best labeled region.

    A region matches when IoU >= IOU_HIT OR at least 80% of the SEGMENT bbox
    area lies inside the region bbox (containment). Among matches, the
    highest-IoU region wins. Returns (label, region_idx) or ("background", None).
    """
    sx, sy, sw, sh = seg_bbox
    seg_area = sw * sh
    best_label, best_idx, best_iou = "background", None, -1.0
    for i, r in enumerate(regions):
        rb = r["bbox"]
        iou = bbox_iou(seg_bbox, rb)
        ix = max(0, min(sx + sw, rb[0] + rb[2]) - max(sx, rb[0]))
        iy = max(0, min(sy + sh, rb[1] + rb[3]) - max(sy, rb[1]))
        contained = seg_area > 0 and ix * iy >= 0.8 * seg_area
        if (iou >= IOU_HIT or contained) and iou > best_iou:
            best_label, best_idx, best_iou = r["label"], i, iou
    return best_label, best_idx


def score_segments(segments, regions, score_fn, frame_area):
    """Pure core. segments: list of {mask, bbox, area}; score_fn: mask->float|None.
    Returns list of {bbox, score, assigned, region_idx}, dropping segments that
    fail the area gate or whose score_fn returns None."""
    out = []
    for seg in segments:
        if seg["area"] < MIN_AREA or seg["area"] > MAX_FRAC * frame_area:
            continue
        s = score_fn(seg["mask"])
        if s is None:
            continue
        label, idx = assign_segment(seg["bbox"], regions)
        out.append({"bbox": seg["bbox"], "score": s,
                    "assigned": label, "region_idx": idx})
    return out


def score_frame(labeled_frame, sam_model, bank):
    """Thin wrapper: run SAM with the frame's policy, then score_segments.
    SAM imported locally so importing this module stays torch-free."""
    from segment_anything import SamAutomaticMaskGenerator

    sl = labeled_frame.sam
    gen = SamAutomaticMaskGenerator(
        sam_model, points_per_side=32,
        pred_iou_thresh=sl["pred_iou"],
        stability_score_thresh=sl["stability"],
        min_mask_region_area=0)
    masks = gen.generate(labeled_frame.image)
    frame_area = labeled_frame.image.shape[0] * labeled_frame.image.shape[1]
    segments = [{"mask": m["segmentation"],
                 "bbox": tuple(int(b) for b in m["bbox"]),
                 "area": int(m["area"])} for m in masks]
    return score_segments(segments, labeled_frame.regions, bank.score,
                          frame_area)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run python -m pytest tests/test_evalcore.py -v`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add evalcore.py tests/test_evalcore.py
git commit -m "feat: pure evalcore (score_segments) + score_frame wrapper"
```

---

### Task 3: Route `make_demo_scenes.py` + `app.py` through the shared core

**Files:**
- Modify: `make_demo_scenes.py` (imports at top; `build_scene` ~`:227-243`; `verify_scenes` ~`:249-326`; remove the now-moved `bbox_iou`/`MIN_AREA,MAX_FRAC,IOU_HIT`)
- Modify: `app.py:50-53`
- Test: `tests/test_demo_scenes.py` (existing — must still pass; add one for the new `build_scene` return)

**Interfaces:**
- Consumes: `evalcore.bbox_iou`, `evalcore.MIN_AREA/MAX_FRAC/IOU_HIT`, `evalcore.score_segments`, `Bank.score`.
- Produces: `build_scene(...) -> (img, drone_bboxes, bird_bboxes)` (was `(img, drone_bboxes)`).

- [ ] **Step 1: Write the failing test**

Add to `tests/test_demo_scenes.py`. The first test is **unguarded** — a
bird-only spec (`drones: []`) never reads the manifest, so the 2-tuple→3-tuple
contract genuinely fails before Step 3 and passes after, even with `renders/`
absent. The second adds drone coverage where renders exist.

```python
def test_build_scene_returns_three_tuple_birds_only():
    from make_demo_scenes import build_scene
    spec = {"name": "t", "sky": "clear", "fog": 0.0, "birds": 2, "drones": []}
    img, drone_bboxes, bird_bboxes = build_scene(
        spec, {}, np.random.default_rng(11))
    assert drone_bboxes == []
    assert len(bird_bboxes) == 2
    assert all(len(b) == 4 for b in bird_bboxes)


@needs_renders
def test_build_scene_returns_drone_and_bird_bboxes():
    from make_demo_scenes import build_scene, load_manifest
    spec = next(s for s in SCENES if s["name"] == "clear_birds")
    img, drone_bboxes, bird_bboxes = build_scene(
        spec, load_manifest(), np.random.default_rng(11))
    assert len(drone_bboxes) == len(spec["drones"])
    assert len(bird_bboxes) == spec["birds"]
    assert all(len(b) == 4 for b in bird_bboxes)
```

Also confirm the existing `from make_demo_scenes import (... bbox_iou ...)` line still imports `bbox_iou` (it will, via re-export in Step 3).

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_demo_scenes.py::test_build_scene_returns_three_tuple_birds_only -v`
Expected: FAIL with `ValueError: not enough values to unpack (expected 3, got 2)`. (This test is unguarded, so it fails regardless of whether `renders/` is present.)

- [ ] **Step 3: Apply the refactor**

(a) In `make_demo_scenes.py`, replace the local geometry definitions. Delete the `bbox_iou` function (`:142-150`) and the `MIN_AREA, MAX_FRAC, IOU_HIT = 40, 0.5, 0.30` line (`:246`). Add near the top imports (after `import numpy as np`):

```python
from evalcore import bbox_iou, score_segments, MIN_AREA, MAX_FRAC, IOU_HIT
```

(`bbox_iou`/`MIN_AREA`/`MAX_FRAC`/`IOU_HIT` are re-exported by this import, so `from make_demo_scenes import bbox_iou` in the existing tests keeps working.)

(b) Change `build_scene` to return bird bboxes. Replace its tail (`:240-243`):

```python
    bird_bboxes = []
    if spec["birds"]:
        bird_bboxes = draw_birds(img, rng, spec["birds"],
                                 region=(100, 80, W - 100, 350), avoid=bboxes)
    return img, bboxes, bird_bboxes
```

(c) Update the call site in `main()` (`:374`):

```python
            img, bboxes, _bird_bboxes = build_scene(spec, manifest, rng,
                                      backgrounds_dir=args.backgrounds)
```

(d) Rewrite the per-segment loop in `verify_scenes` to delegate scoring/assignment to `score_segments`, keeping the pass/fail band logic on top. Replace the body from `arr = np.asarray(...)` through the distractor-failure block (`:272-304`) with:

```python
        arr = np.asarray(Image.open(path).convert("RGB"))
        masks = gen.generate(arr)
        frame_area = arr.shape[0] * arr.shape[1]

        regions = [{"bbox": db, "label": "target"} for db in drone_bboxes]
        segments = [{"mask": m["segmentation"],
                     "bbox": tuple(int(b) for b in m["bbox"]),
                     "area": int(m["area"])} for m in masks]
        scored = score_segments(segments, regions, bank.score, frame_area)

        best = [None] * len(drone_bboxes)
        for s in scored:
            if s["assigned"] == "target":
                i = s["region_idx"]
                if best[i] is None or s["score"] > best[i]:
                    best[i] = s["score"]
            elif band(s["score"], sl["strict"], sl["loose"]) != "reject":
                failures.append(
                    f"{spec['name']}: distractor segment {list(s['bbox'])} "
                    f"scored {s['score']:.3f} "
                    f"({band(s['score'], sl['strict'], sl['loose'])})")
```

(`build_scene` now returns three values, so update the unpack in `main`'s build loop — done in (c). `verify_scenes` receives `built` tuples of `(spec, path, drone_bboxes)` exactly as before, so its signature is unchanged.)

(e) In `app.py`, replace lines `50-53`:

```python
        score = BANK.score(m["segmentation"])
        if score is None:
            continue
```

and delete the now-redundant `v = normalize_mask(...)` / `if v is None` lines they replace. Keep the `import` of `normalize_mask` only if still used elsewhere in `app.py`; otherwise remove it.

- [ ] **Step 4: Run the full existing suite + new test**

Run: `uv run python -m pytest tests/ -v`
Expected: PASS (existing tests green; the new bird-bbox test PASS or SKIPPED if `renders/` absent). No import errors.

- [ ] **Step 5: Integration check (local, needs renders + bank + SAM checkpoint)**

Run: `uv run python make_demo_scenes.py --only clear_birds`
Expected: `verified clear_birds: scores [...]` then `all 1 scene(s) verified`. Confirms the refactor preserved demo-gate behavior. (Skip if assets absent; note it in the commit.)

- [ ] **Step 6: Commit**

```bash
git add make_demo_scenes.py app.py tests/test_demo_scenes.py
git commit -m "refactor: demo gate + app route through evalcore/Bank.score"
```

---

### Task 4: Pure metrics `metrics.py`

**Files:**
- Create: `metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces (all pure, numpy only):
  - `roc_auc(pos, neg) -> float` (NaN if either empty).
  - `recall_at(target_scores, thr, n_targets) -> float` — operational: denominator `n_targets` includes missed targets.
  - `fpr_at(neg_scores, thr) -> float`.
  - `recommend_strict(neg_scores, target_fpr) -> float` — smallest cutoff with FPR ≤ target.
  - `recommend_loose(target_scores, n_targets, target_recall) -> float` — largest cutoff with operational recall ≥ target.
  - `youden_j(pos, neg) -> float` — threshold maximizing TPR−FPR.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_metrics.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import math
from metrics import (roc_auc, recall_at, fpr_at, recommend_strict,
                     recommend_loose, youden_j)


def test_roc_auc_perfect_and_empty():
    assert roc_auc([0.8, 0.9], [0.1, 0.2]) == 1.0
    assert roc_auc([0.5], [0.5]) == 0.5          # all ties -> 0.5
    assert math.isnan(roc_auc([], [0.1]))


def test_recall_counts_missed_in_denominator():
    # 3 segmented target scores, but 5 total targets (2 missed)
    assert recall_at([0.9, 0.8, 0.3], 0.5, n_targets=5) == 2 / 5


def test_fpr_at():
    assert fpr_at([0.1, 0.6, 0.9], 0.5) == 2 / 3


def test_recommend_strict_smallest_cutoff_under_fpr():
    # negatives; want FPR <= 0.0 -> cutoff just above the max negative
    neg = [0.1, 0.2, 0.49]
    thr = recommend_strict(neg, target_fpr=0.0)
    assert fpr_at(neg, thr) == 0.0 and thr > 0.49


def test_recommend_loose_largest_cutoff_meeting_recall():
    ts = [0.9, 0.8, 0.5, 0.4]
    thr = recommend_loose(ts, n_targets=4, target_recall=0.75)  # need >=3 of 4
    assert recall_at(ts, thr, 4) >= 0.75 and thr <= 0.5


def test_youden_j_picks_separating_threshold():
    thr = youden_j([0.8, 0.9], [0.1, 0.2])
    assert 0.2 < thr <= 0.8
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_metrics.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'metrics'`.

- [ ] **Step 3: Write `metrics.py`**

```python
"""Pure scoring metrics for the validation gate. numpy only — no torch/SAM."""

import numpy as np


def roc_auc(pos, neg):
    """Mann-Whitney AUC; ties count as 0.5. NaN if either set is empty."""
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    equal = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * equal) / (pos.size * neg.size))


def recall_at(target_scores, thr, n_targets):
    """Operational recall: (target scores >= thr) / n_targets, where
    n_targets includes missed (unsegmented) targets. NaN if n_targets == 0."""
    if n_targets == 0:
        return float("nan")
    return float(np.sum(np.asarray(target_scores, dtype=float) >= thr)
                 / n_targets)


def fpr_at(neg_scores, thr):
    """Fraction of negative observations scoring >= thr. NaN if none."""
    neg = np.asarray(neg_scores, dtype=float)
    if neg.size == 0:
        return float("nan")
    return float(np.sum(neg >= thr) / neg.size)


def recommend_strict(neg_scores, target_fpr):
    """Smallest cutoff whose FPR <= target_fpr (high-precision line)."""
    neg = np.asarray(neg_scores, dtype=float)
    if neg.size == 0:
        return float("nan")
    cands = np.unique(np.concatenate([neg, neg + 1e-9]))
    feasible = [float(t) for t in cands if fpr_at(neg, t) <= target_fpr]
    return min(feasible) if feasible else float("nan")


def recommend_loose(target_scores, n_targets, target_recall):
    """Largest cutoff whose operational recall >= target_recall."""
    ts = np.asarray(target_scores, dtype=float)
    if ts.size == 0 or n_targets == 0:
        return float("nan")
    cands = np.unique(np.concatenate([ts, ts - 1e-9]))
    feasible = [float(t) for t in cands
                if recall_at(ts, t, n_targets) >= target_recall]
    return max(feasible) if feasible else float("nan")


def youden_j(pos, neg):
    """Threshold maximizing TPR - FPR. NaN if either set is empty."""
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    cands = np.unique(np.concatenate([pos, neg]))
    best_j, best_t = -np.inf, float("nan")
    for t in cands:
        j = np.mean(pos >= t) - np.mean(neg >= t)
        if j > best_j:
            best_j, best_t = j, float(t)
    return best_t
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run python -m pytest tests/test_metrics.py -v`
Expected: PASS (6 passed).

- [ ] **Step 5: Commit**

```bash
git add metrics.py tests/test_metrics.py
git commit -m "feat: pure validation-gate metrics (auc, recall, fpr, recommend)"
```

---

### Task 5: Dataset layer `dataset.py`

**Files:**
- Create: `dataset.py`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `make_demo_scenes.SCENES/load_manifest/build_scene` (synthetic).
- Produces:
  - `LabeledFrame` dataclass: `image: np.ndarray`, `regions: list[dict]`, `sam: dict`, `source: str`.
  - `parse_labels(entries, default_sam) -> list[tuple[str, list[dict], dict]]` — PURE (no image IO); validates each region. Raises `ValueError` on a bad label or bbox.
  - `synthetic_frames(seed=11) -> list[LabeledFrame]`.
  - `real_frames(image_dir, labels_path, default_sam) -> list[LabeledFrame]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_dataset.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest
from dataset import parse_labels

DEFAULT_SAM = {"pred_iou": 0.88, "stability": 0.92}


def test_parse_labels_uses_default_sam_and_normalizes_regions():
    entries = [{"file": "a.png",
                "regions": [{"bbox": [1, 2, 3, 4], "label": "target",
                             "airframe": "shahed-136"},
                            {"bbox": [5, 6, 7, 8], "label": "distractor"}]}]
    out = parse_labels(entries, DEFAULT_SAM)
    assert len(out) == 1
    fname, regions, sam = out[0]
    assert fname == "a.png" and sam == DEFAULT_SAM
    assert regions[0] == {"bbox": (1, 2, 3, 4), "label": "target",
                          "airframe": "shahed-136"}
    assert regions[1] == {"bbox": (5, 6, 7, 8), "label": "distractor"}


def test_parse_labels_per_file_sam_overrides_default():
    entries = [{"file": "a.png", "sam": {"pred_iou": 0.7, "stability": 0.85},
                "regions": [{"bbox": [0, 0, 1, 1], "label": "target"}]}]
    _, _, sam = parse_labels(entries, DEFAULT_SAM)[0]
    assert sam == {"pred_iou": 0.7, "stability": 0.85}


def test_parse_labels_rejects_bad_label_and_bbox():
    bad = [
        {"bbox": [0, 0, 1, 1], "label": "bird"},      # bad label
        {"bbox": [0, 0, 1], "label": "target"},        # wrong length
        {"bbox": [0, 0, 0, 5], "label": "target"},     # zero width
        {"bbox": [0, 0, 5, -3], "label": "target"},    # negative height
        {"bbox": [0, 0, "5", 5], "label": "target"},   # non-numeric
    ]
    for region in bad:
        with pytest.raises(ValueError):
            parse_labels([{"file": "a.png", "regions": [region]}], DEFAULT_SAM)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_dataset.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dataset'`.

- [ ] **Step 3: Write `dataset.py`**

```python
"""Dataset adapters yielding LabeledFrame for the validation gate.

synthetic_frames consumes the existing SCENES roster; real_frames reads an
image dir + labels.json. parse_labels is pure (no image IO) so it is
unit-testable. No top-level torch/SAM import.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class LabeledFrame:
    image: np.ndarray            # (H, W, 3) uint8 RGB
    regions: list                # [{bbox:(x,y,w,h), label, airframe?, pose?}]
    sam: dict                    # {pred_iou, stability}
    source: str


def parse_labels(entries, default_sam):
    """Validate + normalize labels.json entries. Returns
    [(file, regions, sam)]. Raises ValueError on a bad label/bbox."""
    out = []
    for e in entries:
        regions = []
        for r in e["regions"]:
            if r["label"] not in ("target", "distractor"):
                raise ValueError(
                    f"{e['file']}: bad label {r['label']!r}")
            bbox = r["bbox"]
            if (len(bbox) != 4
                    or not all(isinstance(v, (int, float))
                               and not isinstance(v, bool) for v in bbox)):
                raise ValueError(
                    f"{e['file']}: bbox must be 4 numbers [x,y,w,h], got {bbox}")
            x, y, w, h = (int(v) for v in bbox)
            if w <= 0 or h <= 0:
                raise ValueError(
                    f"{e['file']}: bbox w/h must be positive, got {bbox}")
            reg = {"bbox": (x, y, w, h), "label": r["label"]}
            if "airframe" in r:
                reg["airframe"] = r["airframe"]
            if "pose" in r:
                reg["pose"] = tuple(r["pose"])
            regions.append(reg)
        out.append((e["file"], regions, e.get("sam", default_sam)))
    return out


def synthetic_frames(seed=11):
    """Build each SCENES entry into a LabeledFrame (targets + bird distractors).
    Requires renders/ (manifest + view PNGs)."""
    from make_demo_scenes import SCENES, load_manifest, build_scene

    manifest = load_manifest()
    frames = []
    for spec in SCENES:
        rng = np.random.default_rng(seed + sum(spec["name"].encode()) % 1000)
        img, drone_bboxes, bird_bboxes = build_scene(spec, manifest, rng)
        regions = []
        for db, d in zip(drone_bboxes, spec["drones"]):
            regions.append({"bbox": tuple(int(v) for v in db),
                            "label": "target", "airframe": "shahed-136",
                            "pose": tuple(d["pose"])})
        for bb in bird_bboxes:
            regions.append({"bbox": tuple(int(v) for v in bb),
                            "label": "distractor"})
        sl = spec["sliders"]
        frames.append(LabeledFrame(
            np.asarray(img.convert("RGB")), regions,
            {"pred_iou": sl["pred_iou"], "stability": sl["stability"]},
            spec["name"]))
    return frames


def real_frames(image_dir, labels_path, default_sam):
    """Read images + labels.json into LabeledFrames."""
    import json
    import os
    from PIL import Image

    with open(labels_path) as f:
        entries = json.load(f)
    frames = []
    for fname, regions, sam in parse_labels(entries, default_sam):
        img = Image.open(os.path.join(image_dir, fname)).convert("RGB")
        frames.append(LabeledFrame(np.asarray(img), regions, sam, fname))
    return frames
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run python -m pytest tests/test_dataset.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add dataset.py tests/test_dataset.py
git commit -m "feat: dataset layer (LabeledFrame + synthetic/real adapters)"
```

---

### Task 6: Aggregation + `validate.py` orchestration

**Files:**
- Create: `validate.py`
- Test: `tests/test_aggregate.py`

**Interfaces:**
- Consumes: `evalcore.score_frame`, `dataset.synthetic_frames/real_frames`, `metrics.*`, `hdc.Bank`, `hdc.STRICT_THRESHOLD/LOOSE_THRESHOLD`.
- Produces:
  - `aggregate(frames) -> dict` — PURE. `frames` is `list[(source, regions, scored)]` (scored = `score_segments` output). Returns `{target_scores, n_targets, missed, neg_scores, neg_items}` where `neg_items` is `list[{score, bbox, source, kind}]` (`kind` ∈ `"distractor"|"background"`).
  - `build_report(agg, strict, loose, target_fpr, target_recall) -> dict` — PURE. Recommended thresholds + recall/FPR/AUC summary + `warnings` (e.g. recommended strict < loose) + `false_positives`.
  - `main()` — CLI; writes `validation/report.json`, `report.md`, `score_hist.png`, `roc.png`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_aggregate.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from validate import aggregate, build_report


def _scored(assigned, region_idx, score, bbox=(0, 0, 5, 5)):
    return {"bbox": bbox, "score": score,
            "assigned": assigned, "region_idx": region_idx}


def test_aggregate_targets_negatives_and_missed():
    # frame 0: one target hit (max of two segs), one distractor hit, one bg
    regions0 = [{"bbox": (0, 0, 10, 10), "label": "target"},
                {"bbox": (50, 50, 10, 10), "label": "distractor"}]
    scored0 = [_scored("target", 0, 0.6), _scored("target", 0, 0.9),
               _scored("distractor", 1, 0.4), _scored("background", None, 0.2)]
    # frame 1: target present but NOT segmented (missed); no scored target
    regions1 = [{"bbox": (0, 0, 10, 10), "label": "target"}]
    scored1 = []
    agg = aggregate([("frame0", regions0, scored0),
                     ("frame1", regions1, scored1)])
    assert agg["n_targets"] == 2
    assert agg["missed"] == 1
    assert sorted(agg["target_scores"]) == [0.9]      # max of the two segs
    # negatives: one per distractor region (0.4) + each background (0.2)
    assert sorted(agg["neg_scores"]) == [0.2, 0.4]
    # each negative carries its source frame
    assert {it["source"] for it in agg["neg_items"]} == {"frame0"}


def test_build_report_recommends_separate_thresholds():
    agg = {"target_scores": [0.9, 0.85, 0.8], "n_targets": 3, "missed": 0,
           "neg_scores": [0.1, 0.2, 0.49], "neg_items": []}
    rep = build_report(agg, strict=0.78, loose=0.48,
                       target_fpr=0.0, target_recall=0.95)
    assert rep["recommended"]["strict"] > 0.49        # above max negative
    assert rep["recommended"]["loose"] <= 0.8         # keeps >=95% recall
    assert rep["auc"] == 1.0
    assert rep["missed"] == 0 and rep["n_targets"] == 3


def test_build_report_warns_when_recommended_strict_below_loose():
    # clean separation: distractors low, targets high -> FPR met far below the
    # recall line, so rec strict < rec loose (band ordering not jointly enforced)
    agg = {"target_scores": [0.9, 0.9], "n_targets": 2, "missed": 0,
           "neg_scores": [0.1, 0.1], "neg_items": []}
    rep = build_report(agg, strict=0.78, loose=0.48,
                       target_fpr=0.0, target_recall=0.95)
    assert rep["recommended"]["strict"] < rep["recommended"]["loose"]
    assert rep["warnings"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_aggregate.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'validate'`.

- [ ] **Step 3: Write `validate.py`**

```python
"""Validation gate: run the live path over labeled data, measure score
separation, recommend thresholds, list systematic false positives.

Report-only — never edits hdc.py or writes thresholds into code.

Run:
  uv run python validate.py --dataset synthetic
  uv run python validate.py --dataset real --dir <d> --labels <labels.json>
      [--device mps|cpu] [--out validation]
      [--pred-iou 0.88] [--stability 0.92]
      [--target-fpr 0.01] [--target-recall 0.95]
"""

import argparse
import json
import os

import numpy as np

from hdc import Bank, STRICT_THRESHOLD, LOOSE_THRESHOLD
from metrics import (roc_auc, recall_at, fpr_at, recommend_strict,
                     recommend_loose, youden_j)


def aggregate(frames):
    """frames: list of (source, regions, scored). Returns the pure aggregation
    dict. Negative-observation unit (one definition): one max-scoring segment
    per distractor region + each background segment. Each negative keeps its
    source frame for reporting."""
    target_scores, neg_scores, neg_items = [], [], []
    n_targets, missed = 0, 0
    for source, regions, scored in frames:
        per_region = {}      # region_idx -> (score, bbox)
        backgrounds = []
        for s in scored:
            if s["assigned"] in ("target", "distractor"):
                k = s["region_idx"]
                if k not in per_region or s["score"] > per_region[k][0]:
                    per_region[k] = (s["score"], s["bbox"])
            elif s["assigned"] == "background":
                backgrounds.append((s["score"], s["bbox"]))
        for i, r in enumerate(regions):
            if r["label"] == "target":
                n_targets += 1
                if i in per_region:
                    target_scores.append(per_region[i][0])
                else:
                    missed += 1
            elif r["label"] == "distractor" and i in per_region:
                sc, bb = per_region[i]
                neg_scores.append(sc)
                neg_items.append({"score": sc, "bbox": list(bb),
                                  "source": source, "kind": "distractor"})
        for sc, bb in backgrounds:
            neg_scores.append(sc)
            neg_items.append({"score": sc, "bbox": list(bb),
                              "source": source, "kind": "background"})
    return {"target_scores": target_scores, "n_targets": n_targets,
            "missed": missed, "neg_scores": neg_scores, "neg_items": neg_items}


def build_report(agg, strict, loose, target_fpr, target_recall):
    """Pure: turn the aggregation into metrics + recommended thresholds."""
    ts, neg = agg["target_scores"], agg["neg_scores"]
    n = agg["n_targets"]
    seg_recall = (len(ts) / n) if n else float("nan")
    # Per-band FPR (denominator = all negatives): strict band is score >= strict;
    # loose band is loose <= score < strict. Distinct from the cumulative
    # threshold FPR (fpr_at) used to recommend the strict line.
    neg_arr = np.asarray(neg, dtype=float)
    if neg_arr.size:
        strict_band_fpr = float(np.mean(neg_arr >= strict))
        loose_band_fpr = float(np.mean((neg_arr >= loose) & (neg_arr < strict)))
    else:
        strict_band_fpr = loose_band_fpr = float("nan")
    rec_strict = recommend_strict(neg, target_fpr)
    rec_loose = recommend_loose(ts, n, target_recall)
    warnings = []
    if not (np.isnan(rec_strict) or np.isnan(rec_loose)) \
            and rec_strict < rec_loose:
        warnings.append(
            f"recommended strict ({rec_strict:.3f}) < loose ({rec_loose:.3f}): "
            "the target-FPR and target-recall criteria are each satisfied "
            "independently and do not jointly enforce strict >= loose (here the "
            "FPR criterion is met well below the recall criterion). Reported "
            "as-computed, NOT reordered; if both bands are wanted, pick a strict "
            "cutoff >= the loose cutoff.")
    return {
        "n_targets": n,
        "missed": agg["missed"],
        "auc": roc_auc(ts, neg),
        "current": {"strict": strict, "loose": loose},
        "operational_recall": {
            "strict": recall_at(ts, strict, n),
            "loose": recall_at(ts, loose, n)},
        "segmentation_recall": seg_recall,
        "score_recall_given_segmented": {
            "strict": (float(np.mean(np.asarray(ts) >= strict))
                       if ts else float("nan")),
            "loose": (float(np.mean(np.asarray(ts) >= loose))
                      if ts else float("nan"))},
        "fpr_band": {"strict": strict_band_fpr, "loose": loose_band_fpr},
        "fpr_threshold": {"strict": fpr_at(neg, strict),
                          "loose": fpr_at(neg, loose)},
        "recommended": {
            "strict": rec_strict,
            "loose": rec_loose,
            "youden_j": youden_j(ts, neg)},
        "warnings": warnings,
        "false_positives": sorted(
            [it for it in agg["neg_items"] if it["score"] >= loose],
            key=lambda it: -it["score"]),
    }


def _write_md(path, rep):
    r = rep["recommended"]
    lines = [
        "# Validation gate report", "",
        f"- targets: {rep['n_targets']} (missed/unsegmented: {rep['missed']})",
        f"- AUC (target vs distractor): {rep['auc']:.4f}",
        f"- current thresholds: strict {rep['current']['strict']}, "
        f"loose {rep['current']['loose']}",
        f"- operational recall: strict "
        f"{rep['operational_recall']['strict']:.3f}, "
        f"loose {rep['operational_recall']['loose']:.3f}",
        f"- distractor FPR by band: strict {rep['fpr_band']['strict']:.3f}, "
        f"loose {rep['fpr_band']['loose']:.3f}",
        f"- recommended: strict {r['strict']:.3f} (by target-FPR), "
        f"loose {r['loose']:.3f} (by target-recall), "
        f"Youden-J {r['youden_j']:.3f}",
    ]
    for w in rep["warnings"]:
        lines.append(f"- ⚠️ {w}")
    lines += ["", f"## Systematic false positives "
              f"({len(rep['false_positives'])})"]
    for it in rep["false_positives"]:
        lines.append(f"- {it['score']:.3f}  {it['kind']}  bbox {it['bbox']}  "
                     f"frame {it['source']}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _plots(out_dir, agg, rep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = np.asarray(agg["target_scores"], dtype=float)
    neg = np.asarray(agg["neg_scores"], dtype=float)

    fig, ax = plt.subplots()
    allv = (np.concatenate([v for v in (ts, neg) if v.size])
            if (ts.size or neg.size) else np.array([0.0, 1.0]))
    lo, hi = min(0.0, float(allv.min())), max(1.0, float(allv.max()))
    bins = np.linspace(lo, hi, 41)
    if ts.size:
        ax.hist(ts, bins=bins, alpha=0.6, label="targets")
    if neg.size:
        ax.hist(neg, bins=bins, alpha=0.6, label="distractors")
    for x, ls, lab in [(rep["current"]["strict"], "-", "strict"),
                       (rep["current"]["loose"], "--", "loose"),
                       (rep["recommended"]["strict"], ":", "rec strict"),
                       (rep["recommended"]["loose"], "-.", "rec loose")]:
        if not np.isnan(x):
            ax.axvline(x, linestyle=ls, color="k", linewidth=1, label=lab)
    ax.set_xlabel("score")
    ax.set_ylabel("count")
    ax.legend(fontsize=7)
    fig.savefig(os.path.join(out_dir, "score_hist.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots()
    cands = np.unique(np.concatenate([ts, neg])) if (ts.size and neg.size) \
        else np.array([0.0, 1.0])
    tpr = [float(np.mean(ts >= t)) if ts.size else 0.0 for t in cands]
    fpr = [float(np.mean(neg >= t)) if neg.size else 0.0 for t in cands]
    order = np.argsort(fpr)
    ax.plot(np.asarray(fpr)[order], np.asarray(tpr)[order], marker=".")

    def _op(t):  # operating point (FPR, TPR) at threshold t
        return (float(np.mean(neg >= t)) if neg.size else 0.0,
                float(np.mean(ts >= t)) if ts.size else 0.0)

    for t, lab, mk in [(rep["current"]["strict"], "cur strict", "o"),
                       (rep["current"]["loose"], "cur loose", "s"),
                       (rep["recommended"]["strict"], "rec strict", "^"),
                       (rep["recommended"]["loose"], "rec loose", "v")]:
        if not np.isnan(t):
            fx, tx = _op(t)
            ax.scatter([fx], [tx], marker=mk, label=lab, zorder=3)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title(f"ROC (AUC {rep['auc']:.3f})")
    ax.legend(fontsize=7)
    fig.savefig(os.path.join(out_dir, "roc.png"), dpi=120)
    plt.close(fig)


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["synthetic", "real"],
                    default="synthetic")
    ap.add_argument("--dir", default=None, help="real image dir")
    ap.add_argument("--labels", default=None, help="real labels.json")
    ap.add_argument("--out", default="validation")
    ap.add_argument("--device", default=None)
    ap.add_argument("--pred-iou", type=float, default=0.88)
    ap.add_argument("--stability", type=float, default=0.92)
    ap.add_argument("--target-fpr", type=float, default=0.01)
    ap.add_argument("--target-recall", type=float, default=0.95)
    args = ap.parse_args()

    from segment_anything import sam_model_registry
    import detect  # noqa: F401  (MPS float64 monkeypatch)
    from evalcore import score_frame
    from dataset import synthetic_frames, real_frames

    device = args.device or ("mps" if torch.backends.mps.is_available()
                             else "cpu")
    bank = Bank.load("bank.npz")
    sam = sam_model_registry["vit_b"](
        checkpoint="checkpoints/sam_vit_b_01ec64.pth")
    sam.to(device)

    if args.dataset == "synthetic":
        frames = synthetic_frames()
    else:
        if not (args.dir and args.labels):
            ap.error("--dataset real requires --dir and --labels")
        frames = real_frames(args.dir, args.labels,
                             {"pred_iou": args.pred_iou,
                              "stability": args.stability})

    measured = []
    for lf in frames:
        scored = score_frame(lf, sam, bank)
        measured.append((lf.source, lf.regions, scored))
        print(f"measured {lf.source}: {len(scored)} scored segments")

    agg = aggregate(measured)
    rep = build_report(agg, STRICT_THRESHOLD, LOOSE_THRESHOLD,
                       args.target_fpr, args.target_recall)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump({"report": rep, "target_scores": agg["target_scores"],
                   "neg_scores": agg["neg_scores"]}, f, indent=1)
    _write_md(os.path.join(args.out, "report.md"), rep)
    _plots(args.out, agg, rep)
    print(f"\nAUC {rep['auc']:.4f} | recommended strict "
          f"{rep['recommended']['strict']:.3f} loose "
          f"{rep['recommended']['loose']:.3f} -> {args.out}/")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run aggregation tests**

Run: `uv run python -m pytest tests/test_aggregate.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Run the full unit suite**

Run: `uv run python -m pytest tests/ -v`
Expected: PASS (all green; renders-dependent tests skip if assets absent).

- [ ] **Step 6: Integration run (local, needs renders + bank + SAM checkpoint)**

Run: `uv run python validate.py --dataset synthetic`
Expected: per-scene `measured ...` lines, then an `AUC ... | recommended strict ... loose ...` line, and `validation/report.json`, `report.md`, `score_hist.png`, `roc.png` written. (Skip if assets absent; note in commit.)

- [ ] **Step 7: Commit**

```bash
git add validate.py tests/test_aggregate.py
git commit -m "feat: validation gate orchestration + report (validate.py)"
```

---

### Task 7: Document the harness in CLAUDE.md

**Files:**
- Modify: `CLAUDE.md` (Contents list + Commands block)

**Interfaces:** none (docs only).

- [ ] **Step 1: Add the module descriptions**

In the `## Current State` contents list, after the `make_demo_scenes.py` entry, add:

```markdown
- `evalcore.py` — shared per-frame measurement core: `score_segments` (pure: assign each SAM segment to a labeled region + score via injected fn) and `score_frame` (SAM wrapper). The demo gate and the validation gate share this one path.
- `metrics.py` — pure scoring metrics (AUC, operational/segmentation recall, FPR, strict/loose threshold recommendation, Youden-J).
- `dataset.py` — `LabeledFrame` + adapters: `synthetic_frames` (the SCENES roster) and `real_frames` (image dir + `labels.json`); `parse_labels` is pure.
- `validate.py` — validation gate: runs the live path over labeled data, reports score-distribution separation + recommended thresholds + systematic false positives to `validation/`. Report-only (never edits thresholds).
```

- [ ] **Step 2: Add the command**

In the `## Commands` block, after the `make_demo_scenes.py` line, add:

```markdown
uv run python validate.py --dataset synthetic    # validation gate on SCENES
uv run python validate.py --dataset real --dir <d> --labels <labels.json> \
  [--target-fpr 0.01 --target-recall 0.95]       # real-imagery seam
```

- [ ] **Step 3: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: validation gate (evalcore/metrics/dataset/validate) in CLAUDE.md"
```

---

## Self-Review

**Spec coverage:**
- LabeledFrame + SAM policy on frame → Task 5 (`dataset.py`). ✓
- Synthetic adapter (build_scene returns birds) → Tasks 3 + 5. ✓
- Real adapter + labels.json (per-file `sam`, CLI default) → Task 5 + Task 6 CLI. ✓
- Shared eval-core, pure score_segments + score_frame, assignment rule (IoU/containment/tie-break), area gates, raw-score-not-query → Tasks 1, 2. ✓
- Bank.score/_score_and_index, route all raw-score sites → Tasks 1, 3 (detect.py already uses query). ✓
- Metrics: AUC, three recall variants, FPR with one negative unit, strict-by-FPR / loose-by-recall, Youden-J → Tasks 4, 6. ✓
- Negative-observation unit (one per distractor region max + each background) used across distribution/AUC/FPR/threshold/FP-list → Task 6 `aggregate`/`build_report`. ✓
- Missed targets = FN in operational recall, reported separately → Tasks 4, 6. ✓
- Outputs: report.json, report.md, score_hist.png, roc.png → Task 6. ✓
- CLI flags (--target-fpr, --target-recall, --pred-iou, --stability, --device, --out) → Task 6. ✓
- Tests: pure helpers with injected fakes, no torch/SAM import → Tasks 1,2,4,5,6 tests. ✓
- Fixed SAM constants stay constants → Task 2 `score_frame`. ✓

**Placeholder scan:** No TBD/TODO; every code step shows full code. ✓

**Type consistency:** `score_segments` dict shape `{bbox, score, assigned, region_idx}` used identically in Tasks 2, 3, 6. `aggregate` consumes that shape; `build_report` consumes `aggregate`'s dict. `Bank.score(mask)->float|None` produced in Task 1, injected as `score_fn` in Tasks 2/3/6. `LabeledFrame(image, regions, sam, source)` consistent across Tasks 5, 6. ✓
