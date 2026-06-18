# Temporal Path Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the composed VSA temporal subsystem — HDC novelty (ROI trigger) + temporal association (tracker spine) — reusing HLDEO's VSA HDC verbatim, with a synthetic-video generator for ground-truthed dev/test and a report-only eval.

**Architecture:** A second, additive HDC engine (`vsa.py`, vendored from HLDEO) sits alongside the frozen RFF shape engine (`hdc.py`, untouched). A `TrackManager` encodes each detection into a fixed 8-column MAP hypervector, gates candidates by constant-velocity motion prediction, assigns one-to-one, and maintains deterministic accumulator prototypes in a self-managed `TrackPrototypeStore` (HLDEO's `AssociativeMemory` is append-only and not used for tracks). A cheap frame-difference proposer feeds pre-SAM novel-ROI detection; synthetic video from animated renders gives ground-truth tracks.

**Tech Stack:** Python 3.12 (arm64), numpy ≥2, scipy ≥1.14 (`ndimage`), Pillow, matplotlib; SAM/torch only at the integration entry point. Managed by uv.

**Spec:** `docs/superpowers/specs/2026-06-17-temporal-path-design.md`

## Global Constraints

- Run everything with `uv run python <script>`; tests with `uv run python -m pytest`. Never system/Homebrew python.
- `vsa.py` is HLDEO's `hdc.py` **body verbatim** (upstream commit `bf0bc6b`, sha256 `1d23c2aa98c062d1ae9a3c67d7060fda227923119d759055847d8d3bed73a02a`) with only a provenance header prepended above a fixed marker line. Do not edit the body.
- Family is **fixed to MAP** — `encode_batch_map` and `cosine_matrix` are MAP-only. Do not parameterize family in the temporal code.
- The RFF engine `hdc.py` and its frozen constants are **untouched**. VSA is additive.
- Shape-only applies to the RFF matcher; the temporal layer legitimately uses geometry + motion metadata + a pose-derived identity hint, but **no raw appearance/color token**.
- Pure modules (`vsa`, `temporal`, `motion`, `synth_video` trajectory helpers, `temporal_eval` scoring) must have **no top-level torch/segment_anything import**.
- Fixed **8-column feature schema** always: `[cx/W, cy/H, w/W, h/H, w/(w+h), yaw/360, (pitch+90)/180, roll/360]`; missing pose → reserved `UNKNOWN_POSE = 0.5` in the three pose columns. All scalars clipped to `[0,1]`.
- HDC_Det temporal defaults: `dim=4096`, `levels=16`, `budget=256`, `seed=7`, `assoc_thr=0.5`, `gate_radius=120`, `promote_hits=3`, `max_misses=5`.
- Determinism: all randomness via `vsa.make_rng(seed)`; prototype ties broken by a per-manager seeded tie vector (never per-call `map_bundle` randomness).
- This subsystem is **synthetic/prototype** until the real-data validation gate passes; accuracy is reported only on synthetic video (ground truth); real video is compute-only.

---

### Task 1: Vendor `vsa.py` (HLDEO VSA, verbatim)

**Files:**
- Create: `vsa.py`
- Test: `tests/test_vsa.py`

**Interfaces:**
- Produces (from HLDEO, unchanged): `make_rng(seed)`, `FAMILIES`, `map_random(dim, rng, n)->(n,dim) int8`, `make_level_vectors(levels, dim, "map", rng)->(levels,dim)`, `encode_batch_map(feats(n,f), roles(f,dim), book(levels,dim), rng)->(n,dim) int8`, `cosine_matrix(q(dim,), M(k,dim))->(k,)`, `map_bundle`, `AssociativeMemory(family, budget)`.

- [ ] **Step 1: Create `vsa.py` by prepending a provenance header to the verbatim upstream body**

Run:
```bash
SRC=/Users/zhenye/Desktop/Projects/HDLEO_AILEO_OD_Fusion_ONE_CLICK/detector_backend/benchmark/hdc.py
{
  printf '"""Vendored VSA (Vector Symbolic Architecture) HDC primitives.\n\n'
  printf 'VERBATIM copy of the body below from HLDEO_AILEO_OD_Fusion:\n'
  printf '  detector_backend/benchmark/hdc.py @ commit bf0bc6b\n'
  printf 'Renamed vsa.py only to avoid colliding with this repo'"'"'s RFF hdc.py.\n'
  printf 'DO NOT EDIT below the marker; sync from upstream and update the checksum\n'
  printf 'test in tests/test_vsa.py if upstream changes.\n"""\n'
  printf '# === BEGIN VENDORED BODY (verbatim HLDEO hdc.py; do not edit) ===\n'
  cat "$SRC"
} > vsa.py
```
The body after the marker is byte-identical to upstream `hdc.py`.

- [ ] **Step 2: Write the test**

```python
# tests/test_vsa.py
import os, sys, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import vsa

UPSTREAM_SHA = "1d23c2aa98c062d1ae9a3c67d7060fda227923119d759055847d8d3bed73a02a"
MARKER = b"# === BEGIN VENDORED BODY (verbatim HLDEO hdc.py; do not edit) ===\n"


def test_vendored_body_matches_upstream_checksum():
    raw = open(os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "vsa.py"), "rb").read()
    assert raw.count(MARKER) == 1            # exactly one body marker
    body = raw[raw.index(MARKER) + len(MARKER):]
    assert hashlib.sha256(body).hexdigest() == UPSTREAM_SHA


def test_map_primitives_smoke():
    rng = vsa.make_rng(0)
    v = vsa.map_random(64, rng, 1)[0]
    # self-cosine is 1.0
    assert abs(vsa.cosine_matrix(v, v[None, :])[0] - 1.0) < 1e-9
    # encode_batch_map yields bipolar vectors of the right shape
    roles = vsa.map_random(64, rng, 3)
    book = vsa.make_level_vectors(8, 64, "map", rng)
    hv = vsa.encode_batch_map(np.array([[0.1, 0.5, 0.9]]), roles, book, rng)
    assert hv.shape == (1, 64) and set(np.unique(hv)).issubset({-1, 1})


def test_associative_memory_query():
    rng = vsa.make_rng(1)
    mem = vsa.AssociativeMemory("map", budget=8)
    a = vsa.map_random(64, rng, 1)[0]
    mem.add(a, "x")
    label, score = mem.query(a)
    assert label == "x" and score > 0.99
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `uv run python -m pytest tests/test_vsa.py -v`
Expected: PASS (3 passed). (No prior failing step — Task 1 is a vendoring task; the checksum test IS the gate that the copy is exact.)

- [ ] **Step 4: Commit**

```bash
git add vsa.py tests/test_vsa.py
git commit -m "feat: vendor HLDEO VSA HDC as vsa.py (verbatim + checksum test)"
```

---

### Task 2: `synth_video.py` — synthetic video from renders

**Files:**
- Create: `synth_video.py`
- Test: `tests/test_synth_video.py`

**Interfaces:**
- Consumes: `make_demo_scenes.{sky_clear,sky_overcast,composite_drone,load_manifest}`.
- Produces:
  - `trajectory(start, vel, n_frames) -> np.ndarray (n_frames, 2)` — PURE constant-velocity centers.
  - `object_schedule(spec, n_frames) -> list[dict|None]` — PURE; per-frame `{center, width, pose}` or `None` when the object is not yet present. `spec = {start, vel, width, pose, enter_frame}`.
  - `generate(scenario, seed=7, n_frames=12) -> (frames, gt)` — `frames: list[np.ndarray (H,W,3) uint8]`, `gt: list[ list[{id,bbox,pose}] ]`. Scenarios: `"pan"`, `"appearance"`, `"crossing"`. (Needs `renders/`.)

- [ ] **Step 1: Write the failing test (pure helpers — no renders)**

```python
# tests/test_synth_video.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pytest
from synth_video import trajectory, object_schedule

needs_renders = pytest.mark.skipif(
    not os.path.exists("renders/manifest.csv"),
    reason="renders/ absent")


def test_trajectory_constant_velocity():
    c = trajectory((100.0, 50.0), (10.0, -5.0), 3)
    assert np.allclose(c, [[100, 50], [110, 45], [120, 40]])


def test_object_schedule_enter_frame_gates_presence():
    spec = {"start": (100.0, 100.0), "vel": (5.0, 0.0), "width": 60,
            "pose": (0, -90, 30), "enter_frame": 2}
    sched = object_schedule(spec, n_frames=4)
    assert sched[0] is None and sched[1] is None
    assert sched[2]["center"][0] == 100 and sched[3]["center"][0] == 105
    assert sched[2]["pose"] == (0, -90, 30) and sched[2]["width"] == 60
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_synth_video.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'synth_video'`.

- [ ] **Step 3: Write `synth_video.py`**

```python
"""Synthetic video from renders: animate silhouettes along constant-velocity
trajectories, composite onto sky, emit frames + ground-truth tracks.

New module (HLDEO's generate_scene only inspired the seeded-track idea); reuses
this repo's render/composite helpers. Trajectory/schedule helpers are pure and
torch-free; generate() needs renders/.
"""
import numpy as np
from PIL import Image

from make_demo_scenes import (sky_clear, sky_overcast, composite_drone,
                              load_manifest)

W, H = 1280, 720


def trajectory(start, vel, n_frames):
    """Constant-velocity centers: (n_frames, 2)."""
    t = np.arange(n_frames)[:, None]
    return np.asarray(start, float)[None, :] + t * np.asarray(vel, float)[None, :]


def object_schedule(spec, n_frames):
    """Per-frame {center, width, pose} or None before spec['enter_frame']."""
    enter = spec.get("enter_frame", 0)
    # trajectory starts at spec['start'] on the entry frame (origin reset)
    centers = trajectory(spec["start"], spec["vel"], n_frames)
    out = []
    for i in range(n_frames):
        if i < enter:
            out.append(None)
        else:
            out.append({"center": tuple(centers[i - enter]),
                        "width": spec["width"], "pose": spec["pose"]})
    return out


_SCENARIOS = {
    "pan": [dict(start=(300.0, 250.0), vel=(40.0, 8.0), width=90,
                 pose=(0, -90, 30), enter_frame=0)],
    "appearance": [
        dict(start=(300.0, 250.0), vel=(35.0, 0.0), width=90,
             pose=(0, -90, 30), enter_frame=0),
        dict(start=(950.0, 200.0), vel=(-30.0, 10.0), width=70,
             pose=(90, -15, 0), enter_frame=6)],
    "crossing": [
        dict(start=(250.0, 200.0), vel=(60.0, 20.0), width=85,
             pose=(0, -90, 0), enter_frame=0),
        dict(start=(1000.0, 520.0), vel=(-60.0, -20.0), width=85,
             pose=(0, -90, 30), enter_frame=0)],
}


def generate(scenario, seed=7, n_frames=12):
    """Return (frames, gt). gt[i] = list of {id, bbox, pose} for frame i."""
    if scenario not in _SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}")
    rng = np.random.default_rng(seed)
    manifest = load_manifest()
    specs = _SCENARIOS[scenario]
    schedules = [object_schedule(s, n_frames) for s in specs]

    frames, gt = [], []
    for i in range(n_frames):
        bg = sky_clear(W, H, rng) if (i % 2 == 0) else sky_overcast(W, H, rng)
        img = Image.fromarray(bg.copy())
        per_frame = []
        for oid, sched in enumerate(schedules):
            slot = sched[i]
            if slot is None:
                continue
            fname = manifest[tuple(slot["pose"])]
            render = Image.open("renders/" + fname)
            bbox = composite_drone(img, render, slot["center"], slot["width"])
            per_frame.append({"id": oid, "bbox": bbox, "pose": slot["pose"]})
        frames.append(np.asarray(img))
        gt.append(per_frame)
    return frames, gt
```

- [ ] **Step 4: Run pure tests to verify they pass**

Run: `uv run python -m pytest tests/test_synth_video.py -v`
Expected: PASS (2 passed; the render-dependent path is exercised in Task 5/6).

- [ ] **Step 5: Commit**

```bash
git add synth_video.py tests/test_synth_video.py
git commit -m "feat: synthetic video generator from renders (+ ground truth)"
```

---

### Task 3: `motion.py` — pre-SAM frame-difference ROI proposer

**Files:**
- Create: `motion.py`
- Test: `tests/test_motion.py`

**Interfaces:**
- Consumes: `evalcore.{MIN_AREA, MAX_FRAC}`.
- Produces: `MotionProposer(alpha=0.05, thresh=25.0, min_area=MIN_AREA, max_frac=MAX_FRAC)` with `update(frame_rgb) -> list[(x,y,w,h)]` and a running background. numpy + `scipy.ndimage` only.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_motion.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from motion import MotionProposer


def _frame(square=None):
    f = np.full((200, 320, 3), 120, np.uint8)   # flat gray background
    if square is not None:
        x, y, w, h = square
        f[y:y+h, x:x+w] = 255
    return f


def test_static_scene_proposes_nothing_after_warmup():
    mp = MotionProposer(alpha=0.5)
    base = _frame()
    for _ in range(5):
        mp.update(base)
    assert mp.update(base) == []


def test_moving_square_is_proposed():
    mp = MotionProposer(alpha=0.2, thresh=25.0)
    mp.update(_frame())                          # seed background
    boxes = mp.update(_frame(square=(100, 80, 40, 40)))
    assert any(abs(x - 100) < 15 and abs(y - 80) < 15 for x, y, w, h in boxes)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_motion.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'motion'`.

- [ ] **Step 3: Write `motion.py`**

```python
"""Cheap pre-SAM region proposer: frame differencing vs a running background
-> connected components -> bounding boxes. numpy + scipy.ndimage only.
"""
import numpy as np
from scipy import ndimage

from evalcore import MIN_AREA, MAX_FRAC


def _gray(frame):
    return frame[..., :3].mean(axis=2)


class MotionProposer:
    def __init__(self, alpha=0.05, thresh=25.0, min_area=MIN_AREA,
                 max_frac=MAX_FRAC):
        self.alpha = alpha
        self.thresh = thresh
        self.min_area = min_area
        self.max_frac = max_frac
        self.bg = None

    def update(self, frame_rgb):
        """Return list of (x, y, w, h) for changed regions, then update bg."""
        g = _gray(frame_rgb)
        if self.bg is None:
            self.bg = g.copy()
            return []
        diff = np.abs(g - self.bg)
        mask = diff > self.thresh
        self.bg = (1 - self.alpha) * self.bg + self.alpha * g   # update after diff

        frame_area = g.shape[0] * g.shape[1]
        labels, n = ndimage.label(mask)
        boxes = []
        for sl in ndimage.find_objects(labels):
            ys, xs = sl
            x, y = xs.start, ys.start
            w, h = xs.stop - xs.start, ys.stop - ys.start
            area = int(mask[sl].sum())
            if area < self.min_area or area > self.max_frac * frame_area:
                continue
            boxes.append((int(x), int(y), int(w), int(h)))
        return boxes
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run python -m pytest tests/test_motion.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add motion.py tests/test_motion.py
git commit -m "feat: motion.py pre-SAM frame-difference ROI proposer"
```

---

### Task 4: `temporal.py` — detection schema, encoding, `TrackManager`

**Files:**
- Create: `temporal.py`
- Test: `tests/test_temporal.py`

**Interfaces:**
- Consumes: `vsa.{make_rng, map_random, make_level_vectors, encode_batch_map, cosine_matrix}`.
- Produces:
  - `UNKNOWN_POSE = 0.5`
  - `TemporalDetection(bbox, area, source_stage, score=None, verdict=None, pose=None)` dataclass.
  - `feature_columns(det, W, H, use_shape_token=True) -> np.ndarray (8,)` (PURE; raises `ValueError` on degenerate bbox).
  - `Track` (id, state, hits, evidence, misses, center, velocity, last_frame, score_best, verdict_best, bbox). Promotion is driven by `evidence` (SAM loose/strict hits), not raw `hits`.
  - `TrackManager(W, H, dim=4096, levels=16, assoc_thr=0.5, gate_radius=120.0, promote_hits=3, max_misses=5, budget=256, seed=7, use_shape_token=True)` with `update(detections, frame_idx) -> list[Track]` and `rois() -> list[bbox]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_temporal.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pytest
from temporal import TemporalDetection, feature_columns, TrackManager, UNKNOWN_POSE

W, H = 1280, 720


def det(x, y, w=60, h=40, pose=(0, -90, 30), stage="sam"):
    return TemporalDetection(bbox=(x, y, w, h), area=w * h, source_stage=stage,
                             score=0.8, verdict="MATCH_STRICT", pose=pose)


def test_feature_columns_shape_and_unknown_pose():
    f = feature_columns(det(100, 100), W, H, use_shape_token=True)
    assert f.shape == (8,) and np.all((f >= 0) & (f <= 1))
    f0 = feature_columns(TemporalDetection((100, 100, 60, 40), 2400, "motion"),
                         W, H, use_shape_token=True)
    assert f0[5] == UNKNOWN_POSE and f0[6] == UNKNOWN_POSE and f0[7] == UNKNOWN_POSE


def test_feature_columns_rejects_degenerate():
    with pytest.raises(ValueError):
        feature_columns(TemporalDetection((0, 0, 0, 10), 0, "sam"), W, H)


def test_single_object_one_track_promotes():
    tm = TrackManager(W, H, promote_hits=3)
    for i in range(3):
        tracks = tm.update([det(100 + 30 * i, 200)], i)   # steady motion
    assert len(tm.update([det(190, 200)], 3)) == 1
    t = tm.update([det(220, 200)], 4)[0]
    assert t.hits >= 3 and t.state == "confirmed"


def test_new_object_is_novel_and_emits_roi():
    tm = TrackManager(W, H)
    tm.update([det(100, 100)], 0)
    tm.update([det(900, 600)], 1)            # far from track 0's gate -> novel
    assert any(abs(b[0] - 900) < 5 for b in tm.rois())


def test_crossing_keeps_two_stable_ids():
    # Two objects on the same y converge to the same point at the midpoint frame
    # and separate again. Distinct poses + velocity-predicted gating must keep
    # their identities — no ID switch should ever spawn a third track.
    tm = TrackManager(W, H, gate_radius=140)
    seen_ids, tracks = set(), []
    for i in range(10):
        a = det(100 + 80 * i, 360, pose=(0, -90, 0))     # moving right
        b = det(1180 - 80 * i, 360, pose=(90, -15, 0))   # moving left, distinct pose
        tracks = tm.update([a, b], i)
        seen_ids.update(t.id for t in tracks)
    assert seen_ids == {0, 1}          # exactly two tracks ever existed
    assert len(tracks) == 2


def test_motion_associations_do_not_promote():
    # motion-stage detections (no RFF verdict) continue a track kinematically
    # but never accumulate evidence, so the track stays tentative forever.
    tm = TrackManager(W, H, promote_hits=2)
    for i in range(5):
        d = TemporalDetection((100 + 30 * i, 200, 60, 40), 2400, "motion")
        tracks = tm.update([d], i)
    assert tracks[0].state == "tentative" and tracks[0].evidence == 0


def test_two_stage_miss_is_counted_once_per_frame():
    # update() called twice in one frame (motion then sam) must add at most one
    # miss to an untouched track.
    tm = TrackManager(W, H, max_misses=5)
    tm.update([det(100, 200)], 0)            # spawn track 0
    tm.update([], 1)                         # stage 1 of frame 1: empty
    t = tm.update([], 1)[0]                  # stage 2 of same frame 1: empty
    assert t.misses == 1


def test_confirmed_track_decays_and_drops():
    tm = TrackManager(W, H, promote_hits=2, max_misses=2)
    for i in range(2):
        tm.update([det(100 + 30 * i, 200)], i)
    for i in range(2, 6):                          # no detections -> misses
        tm.update([], i)
    assert tm.update([], 6) == []                  # track dropped
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_temporal.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'temporal'`.

- [ ] **Step 3: Write `temporal.py`**

```python
"""Composed VSA temporal subsystem: novelty (ROI trigger) + association
(tracker spine), built on the vendored MAP VSA in vsa.py.

AssociativeMemory is append-only, so tracks are kept in a self-managed store;
each frame the active prototypes are stacked into a matrix for cosine_matrix.
Pure (numpy + vsa) — no torch/SAM import.
"""
from dataclasses import dataclass, field

import numpy as np

import vsa

UNKNOWN_POSE = 0.5
N_FEATURES = 8


@dataclass
class TemporalDetection:
    bbox: tuple            # (x, y, w, h)
    area: int
    source_stage: str      # "motion" | "sam"
    score: float = None
    verdict: str = None
    pose: tuple = None     # (yaw, pitch, roll) or None


def _center(bbox):
    x, y, w, h = bbox
    return (x + w / 2.0, y + h / 2.0)


def _is_sam_evidence(d):
    """Only SAM loose/strict detections count as confirmation evidence.
    Motion proposals and SAM REJECTs propose/continue tracks but never promote."""
    return d.source_stage == "sam" and d.verdict in ("MATCH_STRICT", "MATCH_LOOSE")


def feature_columns(det, W, H, use_shape_token=True):
    """8-column feature vector in [0,1]. Raises ValueError on degenerate bbox."""
    x, y, w, h = det.bbox
    if w <= 0 or h <= 0:
        raise ValueError(f"degenerate bbox {det.bbox}")
    cx, cy = _center(det.bbox)
    geom = [cx / W, cy / H, w / W, h / H, w / (w + h)]
    if use_shape_token and det.pose is not None:
        yaw, pitch, roll = det.pose
        pose = [(yaw % 360) / 360.0, (pitch + 90) / 180.0, (roll % 360) / 360.0]
    else:
        pose = [UNKNOWN_POSE, UNKNOWN_POSE, UNKNOWN_POSE]
    return np.clip(np.array(geom + pose, dtype=float), 0.0, 1.0)


@dataclass
class Track:
    id: int
    center: tuple
    bbox: tuple
    last_frame: int
    accumulator: np.ndarray
    prototype: np.ndarray
    velocity: tuple = (0.0, 0.0)
    hits: int = 1            # kinematic associations (any stage)
    evidence: int = 0        # SAM loose/strict hits — the only thing that promotes
    misses: int = 0
    last_missed_frame: int = -1
    state: str = "tentative"
    score_best: float = None
    verdict_best: str = None


class TrackManager:
    def __init__(self, W, H, dim=4096, levels=16, assoc_thr=0.5,
                 gate_radius=120.0, promote_hits=3, max_misses=5, budget=256,
                 seed=7, use_shape_token=True):
        self.W, self.H, self.dim = W, H, dim
        self.assoc_thr, self.gate_radius = assoc_thr, gate_radius
        self.promote_hits, self.max_misses, self.budget = (
            promote_hits, max_misses, budget)
        self.use_shape_token = use_shape_token
        self.rng = vsa.make_rng(seed)
        self.roles = vsa.map_random(dim, self.rng, N_FEATURES)
        self.book = vsa.make_level_vectors(levels, dim, "map", self.rng)
        self._tie = vsa.map_random(dim, self.rng, 1)[0]   # deterministic tie-break
        self.tracks = []
        self._next_id = 0
        self._rois = []

    def _encode(self, dets):
        feats = np.array([feature_columns(d, self.W, self.H,
                                          self.use_shape_token) for d in dets])
        return vsa.encode_batch_map(feats, self.roles, self.book, self.rng)

    def _proto(self, acc):
        p = np.sign(acc).astype(np.int8)
        p[p == 0] = self._tie[p == 0]
        return p

    def _predict(self, t):
        return (t.center[0] + t.velocity[0], t.center[1] + t.velocity[1])

    def update(self, detections, frame_idx):
        self._rois = []
        dets = [d for d in detections if d.bbox[2] > 0 and d.bbox[3] > 0]
        if dets:
            hvs = self._encode(dets)
        # similarity of every detection to every active track
        pairs = []     # (sim, det_idx, track_idx)
        if self.tracks and dets:
            M = np.stack([t.prototype for t in self.tracks])
            for di, d in enumerate(dets):
                sims = vsa.cosine_matrix(hvs[di], M)
                dc = _center(d.bbox)
                for ti, t in enumerate(self.tracks):
                    pc = self._predict(t)
                    dist = np.hypot(dc[0] - pc[0], dc[1] - pc[1])
                    if dist <= self.gate_radius and \
                            (frame_idx - t.last_frame) <= self.max_misses:
                        pairs.append((float(sims[ti]), di, ti))

        pairs.sort(key=lambda p: -p[0])
        assigned_d, assigned_t = set(), set()
        for sim, di, ti in pairs:
            if di in assigned_d or ti in assigned_t:
                continue
            assigned_d.add(di)
            assigned_t.add(ti)
            self._associate(self.tracks[ti], dets[di], hvs[di], sim, frame_idx)

        for di, d in enumerate(dets):
            if di in assigned_d:
                continue
            self._spawn(d, hvs[di], frame_idx)        # novel event -> ROI

        # Per-frame miss: a track touched this frame (associated or spawned) has
        # last_frame==frame_idx; last_missed_frame makes this idempotent across
        # the two stage calls (motion, sam) within one frame.
        for t in self.tracks:
            if t.last_frame != frame_idx and t.last_missed_frame != frame_idx:
                t.misses += 1
                t.last_missed_frame = frame_idx

        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        self._enforce_budget()
        return list(self.tracks)

    def _associate(self, t, d, hv, sim, frame_idx):
        dc = _center(d.bbox)
        t.velocity = (dc[0] - t.center[0], dc[1] - t.center[1])
        t.center, t.bbox, t.last_frame = dc, d.bbox, frame_idx
        t.hits += 1
        t.misses = 0
        if sim >= self.assoc_thr:                      # strengthen prototype
            t.accumulator = t.accumulator + hv
            t.prototype = self._proto(t.accumulator)
        if _is_sam_evidence(d):                         # only SAM evidence promotes
            t.evidence += 1
            if d.score is not None and (t.score_best is None
                                        or d.score > t.score_best):
                t.score_best, t.verdict_best = d.score, d.verdict
        if t.state == "tentative" and t.evidence >= self.promote_hits:
            t.state = "confirmed"

    def _spawn(self, d, hv, frame_idx):
        acc = hv.astype(np.int64)
        sam = _is_sam_evidence(d)
        t = Track(id=self._next_id, center=_center(d.bbox), bbox=d.bbox,
                  last_frame=frame_idx, accumulator=acc, prototype=self._proto(acc),
                  evidence=1 if sam else 0,
                  score_best=d.score if sam else None,
                  verdict_best=d.verdict if sam else None)
        self._next_id += 1
        self.tracks.append(t)
        self._rois.append(d.bbox)

    def _enforce_budget(self):
        # Budget caps TENTATIVE tracks only; confirmed tracks are real detections
        # and are never evicted by budget (they leave only via miss-decay).
        if len(self.tracks) <= self.budget:
            return
        tentative = [t for t in self.tracks if t.state == "tentative"]
        tentative.sort(key=lambda t: t.last_frame)     # oldest first
        for t in tentative[:len(self.tracks) - self.budget]:
            self.tracks.remove(t)

    def rois(self):
        return list(self._rois)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run python -m pytest tests/test_temporal.py -v`
Expected: PASS (8 passed).

- [ ] **Step 5: Commit**

```bash
git add temporal.py tests/test_temporal.py
git commit -m "feat: temporal.py — VSA TrackManager (gated assoc + novelty + lifecycle)"
```

---

### Task 5: `temporal_eval.py` — synthetic accuracy + report

**Files:**
- Create: `temporal_eval.py`
- Test: `tests/test_temporal_eval.py`

**Interfaces:**
- Consumes: `temporal.{TrackManager, TemporalDetection}`, `synth_video.generate`.
- Produces:
  - `score_tracking(gt, predicted) -> dict` — PURE. `gt`/`predicted` are per-frame lists of `{id, bbox}`; returns `{id_switches, gt_tracks, mostly_tracked, recall, frames}` using per-frame greedy one-to-one IoU matching.
  - `dets_from_gt(gt_frame, rng) -> list[TemporalDetection]` — convert GT boxes to shuffled, jittered `source_stage="sam"` detections (tracker-isolation; no SAM).
  - `run_synthetic(scenario, seed, n_frames) -> dict` — generate video, drive `TrackManager` from GT-derived detections; returns `score_tracking` fields plus `promote_latency`, `tracks_confirmed`, `novelty_hit`. Writes nothing.
  - `main()` — CLI; runs scenarios, writes `temporal_eval/report.json` + `report.md`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_temporal_eval.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from temporal_eval import score_tracking


def test_score_tracking_perfect_no_switches():
    # two GT tracks moving; predicted ids constant and IoU-aligned
    gt = [[{"id": 0, "bbox": (0, 0, 10, 10)}, {"id": 1, "bbox": (100, 0, 10, 10)}],
          [{"id": 0, "bbox": (5, 0, 10, 10)}, {"id": 1, "bbox": (105, 0, 10, 10)}]]
    pred = [[{"id": 7, "bbox": (0, 0, 10, 10)}, {"id": 9, "bbox": (100, 0, 10, 10)}],
            [{"id": 7, "bbox": (5, 0, 10, 10)}, {"id": 9, "bbox": (105, 0, 10, 10)}]]
    r = score_tracking(gt, pred)
    assert r["id_switches"] == 0 and r["gt_tracks"] == 2 and r["recall"] == 1.0


def test_score_tracking_counts_a_switch():
    gt = [[{"id": 0, "bbox": (0, 0, 10, 10)}],
          [{"id": 0, "bbox": (5, 0, 10, 10)}]]
    pred = [[{"id": 1, "bbox": (0, 0, 10, 10)}],
            [{"id": 2, "bbox": (5, 0, 10, 10)}]]   # pred id flips for same GT track
    assert score_tracking(gt, pred)["id_switches"] == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m pytest tests/test_temporal_eval.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'temporal_eval'`.

- [ ] **Step 3: Write `temporal_eval.py`**

```python
"""Report-only evaluation of the temporal subsystem.

Synthetic video has ground truth, so accuracy (ID switches) is measured by
driving the TrackManager from GT-derived detections (tracker isolation, no SAM).
Real video would be compute-only (not implemented here). Writes temporal_eval/.
"""
import argparse
import json
import os

import numpy as np

from temporal import TrackManager, TemporalDetection


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def score_tracking(gt, predicted):
    """ID-switch count via per-frame greedy ONE-TO-ONE IoU matching of GT->pred.
    mostly_tracked uses each GT id's OWN visible-frame count as the denominator
    (so late-appearing tracks aren't undercounted). Per-frame lists of {id,bbox}."""
    last_pred_for_gt, id_switches = {}, 0
    gt_visible, matched = {}, {}
    for gframe, pframe in zip(gt, predicted):
        pairs = sorted(
            ((_iou(g["bbox"], p["bbox"]), gi, pi)
             for gi, g in enumerate(gframe) for pi, p in enumerate(pframe)),
            key=lambda x: -x[0])
        used_g, used_p, frame_match = set(), set(), {}
        for v, gi, pi in pairs:
            if v < 0.3 or gi in used_g or pi in used_p:
                continue
            used_g.add(gi); used_p.add(pi)
            frame_match[gframe[gi]["id"]] = pframe[pi]["id"]
        for g in gframe:
            gid = g["id"]
            gt_visible[gid] = gt_visible.get(gid, 0) + 1
            if gid in frame_match:
                matched[gid] = matched.get(gid, 0) + 1
                pid = frame_match[gid]
                if gid in last_pred_for_gt and last_pred_for_gt[gid] != pid:
                    id_switches += 1
                last_pred_for_gt[gid] = pid
    mostly = sum(1 for gid in gt_visible
                 if matched.get(gid, 0) >= 0.8 * gt_visible[gid])
    total_vis = sum(gt_visible.values())
    recall = (sum(matched.values()) / total_vis) if total_vis else float("nan")
    return {"id_switches": id_switches, "gt_tracks": len(gt_visible),
            "mostly_tracked": mostly, "recall": recall, "frames": len(gt)}


def dets_from_gt(gt_frame, rng):
    """GT boxes -> shuffled, jittered SAM-stage detections (tracker isolation)."""
    order = rng.permutation(len(gt_frame))
    dets = []
    for k in order:
        g = gt_frame[k]
        x, y, w, h = g["bbox"]
        jx, jy = rng.normal(0, 2, size=2)
        dets.append(TemporalDetection(
            bbox=(int(x + jx), int(y + jy), w, h), area=w * h,
            source_stage="sam", score=0.85, verdict="MATCH_STRICT",
            pose=g["pose"]))
    return dets


def run_synthetic(scenario, seed=7, n_frames=12):
    """Drive TrackManager from GT-derived detections (tracker isolation, no SAM)
    and report accuracy + promote latency + novelty hit."""
    from synth_video import generate
    _frames, gt = generate(scenario, seed=seed, n_frames=n_frames)
    rng = np.random.default_rng(seed + 1)
    tm = TrackManager(1280, 720)
    predicted = []
    first_seen, confirmed_at, spawn_frames = {}, {}, []
    prev_ids = set()
    for i, gframe in enumerate(gt):
        tracks = tm.update(dets_from_gt(gframe, rng), i)
        predicted.append([{"id": t.id, "bbox": t.bbox} for t in tracks])
        cur_ids = set()
        for t in tracks:
            cur_ids.add(t.id)
            first_seen.setdefault(t.id, i)
            if t.state == "confirmed" and t.id not in confirmed_at:
                confirmed_at[t.id] = i
        spawn_frames += [i] * len(cur_ids - prev_ids)
        prev_ids = cur_ids
    latencies = [confirmed_at[tid] - first_seen[tid] for tid in confirmed_at]
    # novelty hit: did a track spawn within 1 frame of the appearance frame (6)?
    novelty_hit = (any(abs(f - 6) <= 1 for f in spawn_frames)
                   if scenario == "appearance" else None)
    return {"scenario": scenario, **score_tracking(gt, predicted),
            "promote_latency": float(np.mean(latencies)) if latencies else None,
            "tracks_confirmed": len(confirmed_at),
            "novelty_hit": novelty_hit}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="temporal_eval")
    ap.add_argument("--n-frames", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    results = [run_synthetic(s, args.seed, args.n_frames)
               for s in ("pan", "appearance", "crossing")]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump({"synthetic": results, "data": "synthetic",
                   "note": "accuracy on synthetic GT only; real video would be "
                           "compute-only"}, f, indent=1)
    lines = ["# Temporal eval (synthetic)", ""]
    for r in results:
        lines.append(
            f"- {r['scenario']}: {r['gt_tracks']} GT tracks, "
            f"{r['id_switches']} ID switches, recall {r['recall']:.2f}, "
            f"{r['mostly_tracked']} mostly-tracked, "
            f"promote latency {r['promote_latency']}, "
            f"novelty_hit {r['novelty_hit']} over {r['frames']} frames")
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run unit tests to verify they pass**

Run: `uv run python -m pytest tests/test_temporal_eval.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Integration run (needs renders/)**

Run: `uv run python temporal_eval.py --n-frames 12`
Expected: three printed scenario dicts and `temporal_eval/report.json` + `report.md` written; `pan` 1 GT track, `appearance` 2 GT tracks with `novelty_hit` True, `crossing` 2 GT tracks; `id_switches` 0 and `recall` near 1.0 across scenarios; `promote_latency` a small integer. (Tracker isolation — no SAM.)

- [ ] **Step 6: Commit**

```bash
git add temporal_eval.py tests/test_temporal_eval.py
git commit -m "feat: temporal_eval.py — synthetic tracking accuracy report"
```

---

### Task 6: `track_video.py` — full e2e integration (SAM + RFF + tracker)

**Files:**
- Create: `track_video.py`
- Test: covered by the integration run (needs SAM + bank + renders).

**Interfaces:**
- Consumes: `detect.build_sam`, `hdc.Bank`, `evalcore` area gates, `motion.MotionProposer`, `temporal.{TrackManager, TemporalDetection}`, `synth_video.generate`.

- [ ] **Step 1: Write `track_video.py`**

```python
"""Full temporal-path e2e on a frame sequence: spatial SAM discovery + motion
ROI proposal -> RFF bank query -> VSA TrackManager. Demo/integration entry point;
the single-image detect.py path is unchanged.

Scope: SAM runs FULL-FRAME every frame (discovery anchor) and motion boxes are
fed to the tracker as motion-stage proposals. Using tm.rois() to crop SAM to
proposed ROIs (skipping full-frame work between discovery beats) is the spec's
guarded optimization and is intentionally NOT done here — this entry point
favors correctness over the SAM-cost saving. The `motion_rois` count is logged
for visibility into what the optimization would target.

Usage:
  uv run python track_video.py --scenario crossing --n-frames 8 [--device mps|cpu]
"""
import argparse
import json

import numpy as np
import torch

from hdc import Bank
from evalcore import MIN_AREA, MAX_FRAC
from motion import MotionProposer
from temporal import TrackManager, TemporalDetection
import detect  # noqa: F401  (MPS float64 monkeypatch + build_sam)


def _sam_detections(gen, bank, frame):
    masks = gen.generate(frame)
    fa = frame.shape[0] * frame.shape[1]
    dets = []
    for m in masks:
        area = int(m["area"])
        if area < MIN_AREA or area > MAX_FRAC * fa:
            continue
        q = bank.query(m["segmentation"])
        if q is None:
            continue
        score, verdict, pose = q
        x, y, w, h = (int(v) for v in m["bbox"])
        dets.append(TemporalDetection((x, y, w, h), area, "sam",
                                      score=score, verdict=verdict, pose=tuple(pose)))
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="crossing")
    ap.add_argument("--n-frames", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="track_video_out.json")
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")

    from synth_video import generate
    frames, gt = generate(args.scenario, n_frames=args.n_frames)
    gen = detect.build_sam(device, pred_iou=0.88, stability=0.92)
    bank = Bank.load("bank.npz")
    mp = MotionProposer()
    tm = TrackManager(1280, 720)

    log = []
    for i, frame in enumerate(frames):
        motion_boxes = mp.update(frame)
        tm.update([TemporalDetection(b, b[2] * b[3], "motion") for b in motion_boxes], i)
        rois_before = len(tm.rois())
        tracks = tm.update(_sam_detections(gen, bank, frame), i)
        confirmed = [t for t in tracks if t.state == "confirmed"]
        log.append({"frame": i, "motion_rois": rois_before,
                    "tracks": len(tracks), "confirmed": len(confirmed),
                    "track_ids": [t.id for t in tracks]})
        print(f"frame {i}: {len(motion_boxes)} motion boxes, {len(tracks)} tracks, "
              f"{len(confirmed)} confirmed")

    with open(args.out, "w") as f:
        json.dump({"scenario": args.scenario, "frames": log}, f, indent=1)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the full unit suite (must stay green)**

Run: `uv run python -m pytest tests/ -q`
Expected: PASS (all green; `track_video.py` has no unit test — it's the integration entry point).

- [ ] **Step 3: Integration run (needs SAM + bank + renders)**

Run: `uv run python track_video.py --scenario crossing --n-frames 6`
Expected: per-frame lines printing motion-box and track counts; ends with `track_video_out.json`. SAM dominates runtime (~7.5s/frame). Success = completes without error, tracks persist across frames (track ids recur), and the two crossing objects produce a small, stable set of track ids.

- [ ] **Step 4: Commit**

```bash
git add track_video.py
git commit -m "feat: track_video.py — full temporal-path e2e (SAM+RFF+VSA tracker)"
```

---

### Task 7: Document the temporal subsystem in CLAUDE.md

**Files:**
- Modify: `CLAUDE.md` (Contents list + Commands)

- [ ] **Step 1: Add module descriptions**

After the `validate.py` entry in `## Current State`, add:

```markdown
- `vsa.py` — vendored VSA (Vector Symbolic Architecture) HDC from HLDEO (`detector_backend/benchmark/hdc.py` @ bf0bc6b), body verbatim + provenance header. MAP family primitives used by the temporal subsystem; distinct from the RFF `hdc.py`.
- `motion.py` — pre-SAM frame-difference ROI proposer (running background → connected components).
- `synth_video.py` — synthetic video from animated renders (+ ground-truth tracks); scenarios pan/appearance/crossing.
- `temporal.py` — VSA `TrackManager`: encodes detections (8-col geometry+pose), gated one-to-one association via constant-velocity prediction, deterministic accumulator prototypes, tentative→confirmed lifecycle, novel-ROI emission.
- `temporal_eval.py` — report-only synthetic tracking accuracy (ID switches) → `temporal_eval/`.
- `track_video.py` — full temporal-path e2e on a frame sequence (motion ROI + SAM → RFF bank → VSA tracker).
```

- [ ] **Step 2: Add commands**

After the `validate.py` lines in `## Commands`, add:

```markdown
uv run python temporal_eval.py            # synthetic tracking accuracy report
uv run python track_video.py --scenario crossing --n-frames 6   # full temporal e2e
```

- [ ] **Step 3: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: temporal subsystem (vsa/motion/synth_video/temporal/eval) in CLAUDE.md"
```

---

## Self-Review

**Spec coverage:**
- Vendored `vsa.py` verbatim + checksum → Task 1. ✓
- MAP-only, fixed schema, defaults → Tasks 1, 4 + Global Constraints. ✓
- `motion.py` pre-SAM proposer → Task 3. ✓
- Feature encoding (8-col, UNKNOWN_POSE, degenerate reject) → Task 4. ✓
- `TrackPrototypeStore`/`TrackManager`: rebuilt prototype matrix + `cosine_matrix`, gated one-to-one assoc, deterministic accumulator prototypes, lifecycle (promote/decay/drop/budget), ROIs → Task 4. ✓
- `TemporalDetection` schema, two-stage update → Task 4 + Task 6. ✓
- Synthetic video + GT (pan/appearance/crossing) → Task 2. ✓
- ID-switch / novelty / lifecycle tests → Task 4; tracking accuracy report → Task 5. ✓
- Honest scope (synthetic accuracy only; real compute-only) → Task 5 report note. ✓
- Full e2e integration → Task 6. ✓
- SR deferred; RFF `hdc.py` untouched → no task modifies `hdc.py`. ✓

**Placeholder scan:** No TBD/TODO; every code step has complete code. ✓

**Type consistency:** `TemporalDetection(bbox, area, source_stage, score, verdict, pose)` identical across Tasks 4/5/6. `feature_columns(det, W, H, use_shape_token)` consistent. `TrackManager(W, H, ...)` and `.update(detections, frame_idx)->list[Track]`, `.rois()` consistent across Tasks 4/5/6. `score_tracking(gt, predicted)` and `{id,bbox}` per-frame shape consistent across Task 5 test + impl. `Bank.query` unpacked as `(score, verdict, pose)` in Task 6, matching `hdc.py`. `vsa.cosine_matrix(q, M)` / `encode_batch_map(feats, roles, book, rng)` match the vendored signatures. ✓
