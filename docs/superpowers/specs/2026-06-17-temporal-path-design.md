# Temporal Path — Design (composed VSA event-detection + association)

**Date:** 2026-06-17
**Status:** Approved (brainstorming session)
**Implements:** the **temporal path** of the north-star runtime
(`2026-06-15-northstar-architecture-design.md` §1) — the diagram's
`HDC event detection (temporal) → … → SAM` branch and the track-centric
spine downstream — built on the HDC signal processing from the
**HDLEO_AILEO_OD_Fusion** project.

## Purpose

Add a temporal subsystem to the (working) single-frame spatial path so the
pipeline can (a) trigger segmentation where something *new* appears and
(b) link detections into tracks over time. Both are done with the **VSA
(Vector Symbolic Architecture) HDC** from HLDEO — reused verbatim — not with a
Kalman filter. Per HLDEO's `tracking.py`, an HDC cosine match is elementwise
with **no O(m³) matrix inversion** — `O(num_tracks · D)` per detection and
`O(num_detections · num_tracks · D)` per frame (the cosine is one query against
`k` prototype rows; HLDEO multiplies its cosine FLOPs by `len(bank)`). The
honest caveat (a well-modelled Kalman state can be more accurate) is carried
forward and measured, not hidden.

This spec does **not** cover super-resolution (the diagram's SR box) — that is a
learned model with its own shape-leak guardrail and gets its own spec. After
this spec, SR is the only remaining unfilled box in the runtime diagram.

## The unifying hypothesis

Novelty detection and track association share the **same max-similarity
primitive** — a cosine of a candidate hypervector against a set of prototypes.
Each frame, every candidate detection is encoded into a MAP hypervector and
cosine-matched against the **active track prototypes** (a matrix rebuilt each
frame inside `temporal.py` — *not* HLDEO's `AssociativeMemory`, which is
append-only; see §3):

- **a spatial/recency gate passes (a track predicts this location) → associate**
  to the best gated track; HV similarity ranks among multiple gated candidates
  and decides whether to *strengthen* the prototype → *tracker*
- **no gated track at all → novel event** (spawn a tentative track, emit an ROI
  for SAM) → *event detector*

The motion gate is the authoritative spatial prior; HV similarity refines
assignment and strengthening but does **not** by itself turn a well-gated
detection into "novel" (that would make fast objects spuriously novel).

That novelty and association can be driven from *one* prototype set is a
**design hypothesis this spec evaluates on synthetic video**, not an asserted
fact — HLDEO demonstrates the novelty max-cosine (`novelty.py`) and the
association *compute* (`tracking.py`) separately, never a combined
associative-memory tracker. The goal is to realize the north-star tracker spine
(tentative→confirmed promotion, decay-through-misses) using a VSA cosine match
instead of a Kalman update; whether shared prototypes suffice is measured, not
assumed.

## Reused HDC (HLDEO) — vendored verbatim

The source of truth is `detector_backend/benchmark/hdc.py` in
`/Users/zhenye/Desktop/Projects/HDLEO_AILEO_OD_Fusion_ONE_CLICK`. Its **body is
copied verbatim** into HDC_Det as `vsa.py` (only a provenance header is
prepended; the file is renamed solely to avoid colliding with HDC_Det's existing
RFF engine in `hdc.py`). Used primitives:

- **Family: MAP** (bipolar ±1) — HLDEO's `tracking.py` and `novelty.py` both use
  it. The temporal subsystem is **MAP-only**: `encode_batch_map` is MAP-specific
  (`hdc.py:154-171`) and `cosine_matrix` casts to float64 (not FHRR-complex-safe,
  `hdc.py:138-151`). FHRR/HRR are vendored but **out of scope** here — using them
  would require family-specific batch encoders + similarity paths. The MAP family
  name is from `FAMILIES` (`hdc.py:28`).
- `make_level_vectors(levels, dim, family, rng)` — graded scalar codebook.
- `encode_batch_map(feats, role_vecs, level_book, rng)` — role-filler encode of a
  batch of feature rows into bipolar hypervectors (MAP-only).
- `cosine_matrix(q, M)` — vectorised cosine of one HV against a `k`-row bank
  (`O(k · D)`).
- `AssociativeMemory(family, budget)` — append-only FIFO store with `add` /
  `query` / `max_similarity`. **No update/remove/rebuild API and no exposed
  matrix** (`hdc.py:257-280`) — so it does **not** back the active-track set
  (see §3); it may optionally hold a static "background/normal" novelty memory.
- `make_rng(seed)` — all randomness is seeded/reproducible.

**Defaults (HDC_Det temporal choices, not HLDEO-wide):** `dim = 4096`, MAP, fixed
seed, prototype budget 256. (For reference HLDEO varies these: tracking
`_DIM=4096`; novelty `_DIM=8192`, budget 64; `AssociativeMemory` default budget
256.) `vsa.py` is the upstream `hdc.py` **verbatim plus a provenance header**
(source path + upstream commit SHA, "do not edit; sync from upstream"); a test
asserts the vendored body matches the upstream body (checksum of everything below
the header). HDC_Det's RFF `hdc.py` is **untouched** — VSA is purely additive, a
second HDC engine for a different job (temporal identity, not silhouette shape).

## Components

### 1. `vsa.py` — vendored VSA core

Verbatim copy of HLDEO `hdc.py` (see above). No behavioral changes. Provenance
header only.

### 2. `motion.py` — pre-SAM region proposer

Cheap candidate regions from temporal change, so the event detector can run
*without* paying SAM's ~8–13 s/frame on every frame:

- `propose(frame, background) -> list[bbox]`: frame-difference (current vs a
  running background/previous frame) → threshold → connected components →
  bounding boxes, filtered by the existing area gates (`MIN_AREA`, `MAX_FRAC`
  from `evalcore`). numpy/PIL/`scipy.ndimage` only — no torch/SAM.
- A simple running-background model (e.g. exponential update) lives here.

This is the cheap localizer; the HDC scores novelty on its candidates.

### 3. `temporal.py` — feature encoding + `TrackManager`

**Feature vector per detection.** Each scalar is mapped into `[0, 1]` (the level
codebook domain) with explicit, clipped transforms — `levels` is a config knob
(default 16):

- `cx/W`, `cy/H` — center, clipped to `[0,1]`.
- `w/W`, `h/H` — size, clipped to `[0,1]`.
- `aspect` as `w/(w+h)` — naturally in `(0,1)` (not the unbounded `w/h`).
- Degenerate/malformed boxes (`w<=0` or `h<=0`) are rejected before encoding.

**Fixed 8-column schema** (so every hypervector lives in the *same* feature
space and can share one prototype matrix/accumulator). The columns are always:
the five geometric scalars **plus three pose columns** from the RFF `Bank.query`
`best_pose` (the public `(yaw,pitch,roll)`, NOT a private bank row index, NOT
`_score_and_index`): `yaw/360`, `(pitch+90)/180`, `roll/360`, each with its own
role vector (`encode_batch_map` consumes scalar `[0,1]` columns, so pose is three
columns, not a tuple). Pose is symmetry-ambiguous (`CLAUDE.md`) — acceptable
because these columns are only an *identity hint*, not a claim.

When pose is unavailable (pre-SAM motion detections have no RFF result), the
three pose columns are filled with a **reserved "unknown" level** (a fixed
constant value shared by all pose-less detections) — the column count never
changes. A motion-only track's pose columns become meaningful once a gated SAM
detection contributes real pose to its accumulator. (`use_shape_token=false`
forces the unknown level for all detections, for ablation.)

Encoding uses `vsa.encode_batch_map` (MAP) with one role vector per feature
dimension and a shared level codebook — the exact HLDEO encoder.

**One detection schema, two stages.** `TrackManager.update` takes a list of a
single `TemporalDetection` type:

```
TemporalDetection:
  bbox: (x, y, w, h)            # required
  area: int                     # required (area gate)
  source_stage: "motion"|"sam"  # which path produced it
  score:  float | None          # RFF score, set only when source_stage=="sam"
  verdict: str | None           # MATCH_STRICT/LOOSE/REJECT, sam only
  pose:   (yaw,pitch,roll)|None  # best_pose, sam only -> shape-token columns
```

`update(detections, frame_idx)` is called **once per stage**: pre-SAM with
`source_stage="motion"` detections (no pose → pose columns use the reserved
unknown level; novel ones produce ROIs), and post-query with
`source_stage="sam"` detections (carry score/pose → real pose columns, RFF
evidence fused into the track). A tentative
track spawned pre-SAM is **reconciled** when a post-query SAM detection falls in
its gate the same or a later frame: it associates to that track (no duplicate),
and the SAM detection's RFF evidence is what drives promotion. So motion only
*proposes*; SAM detections *confirm* — tentative motion-only tracks that never
get a gated SAM detection decay and drop like any other.

**Why raw absolute geometry alone is not enough** (and how this design handles
it): a moving object's `cx,cy` drift across frames, so a pure
absolute-position hypervector would read a tracked object as *novel* and would
swap identities when two tracks cross. Therefore association is **gated and
one-to-one**, not nearest-cosine-wins:

**`TrackPrototypeStore` + `TrackManager`** (in `temporal.py`; `AssociativeMemory`
is *not* used for tracks because it is append-only with no update/remove and no
exposed matrix). The store keeps a list of active `Track`s, each with a current
prototype HV, last bbox, velocity estimate, evidence/miss counters, and state.
`TrackManager.update(detections, frame_idx) -> list[Track]`:

1. Encode all detections (batch) → detection HVs.
2. Build the active-prototype **matrix M** from current tracks (rebuilt each
   frame); `vsa.cosine_matrix(det_hv, M)` gives each detection's similarity to
   every track — `O(num_dets · num_tracks · D)`.
3. **Gate** each (detection, track) pair: eligible only if the detection bbox is
   within a motion-predicted radius of the track's predicted next position
   (constant-velocity prediction) and the track was seen recently. This stops
   position drift from reading as novelty and stops far-apart crossings from
   swapping.
4. **One-to-one assignment** over gated pairs by descending similarity (greedy;
   each detection and each track used at most once).
5. Each gated, assigned detection → **associate** to its track: update
   bbox/velocity, increment evidence, reset miss counter. If sim ≥ `assoc_thr`
   also **strengthen** the prototype; if sim < `assoc_thr`, associate but do
   **not** strengthen (loose-band semantics). The gate, not the HV score, decides
   association.
6. A detection with **no gated track** → **novel event**: spawn a TENTATIVE track
   and add its bbox to the ROI list.
7. Tracks with no assignment this frame → increment miss counter.

**Deterministic prototype update.** Each track keeps an integer **accumulator**
= running sum of its member ±1 HVs; the prototype is `sign(accumulator)` with
ties broken by the manager's seeded rng. Strengthening adds the new HV to the
accumulator and re-signs. This is deterministic given the seed (avoids
`map_bundle` re-randomizing tied dimensions frame to frame) while staying within
the vendored MAP semantics.

- **Lifecycle**: TENTATIVE → CONFIRMED after `promote_hits` associations within a
  window; CONFIRMED **decays** through misses, dropped after `max_misses`;
  dropped tracks are removed from the store (so the prototype matrix stays the
  active set). A `budget` caps simultaneous tracks (evict oldest TENTATIVE).
- `rois() -> list[bbox]`: novel-event ROIs to hand SAM this frame.
- Track-level verdict: fused RFF evidence over frames (a CONFIRMED track carrying
  strict-band hits = airframe; a long-lived loose-band track = "drone-like,
  tracked"), not a single frame's score.

numpy + `vsa` only — no torch/SAM import (unit-testable with fixture HVs).
Tests cover association on fixture HVs, **explicit ID-switch scenarios**
(two crossing tracks keep their IDs), novelty on an appearing object, and the
full lifecycle (promote/decay/drop).

### 4. `synth_video.py` — synthetic video from renders

**New module.** It borrows only the *idea* of HLDEO's `generate_scene` (seeded
synthetic tracks) — HLDEO's version emits abstract point tracks + shuffled point
detections (`data.py:93-121`), not rendered frames, bboxes, occlusion, or pose.
`synth_video.py` instead reuses HDC_Det's own render/composite helpers:

- Animate one or more renders along trajectories across N frames (translate +
  scale + optional pose-index drift), composite onto sky (+ optional bird
  clutter), reusing `make_demo_scenes` sky/composite helpers.
- Emit `(frames, ground_truth)` where `ground_truth[i]` is a list of
  `{id, bbox, pose}` for frame `i`. Seeded/deterministic.
- Built-in scenarios: **appearance** (a new object enters at frame k → novelty
  test), **crossing/occlusion** (two tracks cross → ID-switch test), and a plain
  single-track pan.

### 5. `temporal_eval.py` — report-only harness

Mirrors `validate.py`'s discipline:

- **Synthetic video (GT available)** → accuracy: ID-switch count, an association
  recall (matched / GT-visible frames, the MOTA-style proxy), novelty hit (does
  it spawn a track at the appearance frame within a tolerance), and
  tentative→confirmed latency.
- **Compute comparison (HDC cosine vs Kalman update)** is **deferred** — it is a
  standalone benchmark that already exists in HLDEO (`experiments/tracking.py`)
  and reproducing it here would require vendoring `KalmanCV` + timing harness.
  Cross-reference HLDEO rather than duplicate it; revisit if a self-contained
  compute panel is wanted later.
- **Real video (no GT)** → would be **compute-only + qualitative** overlay,
  accuracy explicitly NOT reported (HLDEO `run_user` honesty). This path is
  **deferred** to when real video exists — this build implements the synthetic
  path only.
- Writes `temporal_eval/` (`report.json` + `report.md`). Static plots are
  **deferred** (the synthetic metrics are small scalar tables; plotting adds no
  signal yet). Report-only; never edits thresholds or `hdc.py`/`vsa.py`.

## Data flow (pipeline integration)

```
video frame
 ├─ PRE-SAM (temporal path): motion.propose → temporal.encode → gate check
 │      (no gated track → novel event)
 │      novel ROI ───────────────────────────────────────────────┐
 ├─ SPATIAL path (periodic full-frame discovery beat): SAM ───────┤
 │                                                                ▼
 │                            [SR deferred]   SAM on ROI / full frame
 │                                                                ▼
 │                      normalize → RFF encode → bank query   (hdc.py, unchanged)
 │                            → (score, verdict, best_pose)
 │                                                                ▼
 └─ POST-QUERY: TrackManager.update(detections, frame_idx)
        encode (geometry + RFF pose token) → cosine vs active prototype matrix
        (TrackPrototypeStore, rebuilt each frame — not AssociativeMemory)
        → gated one-to-one associate / spawn-tentative → lifecycle
        → track-level verdicts + ROIs
```

`detect.py`'s per-frame path and the RFF engine stay intact; the temporal
subsystem wraps them with a pre-SAM trigger and a post-query tracker. A thin
`track_video.py` entry point (or a `--video` mode) drives a frame sequence
through this loop for demos; the existing single-image `detect.py` is unchanged.

## Invariants & honesty

- RFF `hdc.py` untouched; `vsa.py` vendored verbatim with a provenance header.
- The **RFF bank stays shape-only** — no temporal/geometry/appearance signal
  enters silhouette matching. The temporal subsystem is a *separate* layer that
  legitimately uses **geometry + motion metadata** (bbox kinematics, frame
  difference for ROI proposal) and a pose-derived identity hint; it encodes **no
  raw appearance/color token**. "Shape-only" constrains the matcher, not the
  tracker.
- Accuracy reported only where ground truth exists (synthetic). Real video is
  compute-only + qualitative.
- Deterministic/seeded throughout (`vsa.make_rng`).
- SR remains deferred to its own spec.

## Thresholds (initial, to be calibrated on synthetic video — report-only)

`assoc_thr`, `promote_hits`, `max_misses`, `budget`, `dim`, `gate_radius`,
`levels` are config with sensible **HDC_Det temporal defaults** (`dim=4096`,
`budget=256`, `levels=16`). The family is **fixed to MAP** (not a config knob —
`encode_batch_map`/`cosine_matrix` are MAP-only here). `temporal_eval.py`
measures how the thresholds behave on synthetic video; it recommends, it does not
hard-code.

## Non-goals

- No super-resolution (separate spec).
- No change to the RFF encoder, bank, or frozen constants.
- No real-video accuracy claims (no ground truth).
- No new VSA math — `vsa.py` is HLDEO's code unmodified.

## Trust status

Per the north-star (`2026-06-15-northstar-architecture-design.md` §3 + build
order), runtime expansions are **not trusted until the real-data validation gate
passes**. This temporal subsystem is therefore explicitly **synthetic /
prototype**: it is developed and measured on synthetic video (where ground truth
exists) and reports real video compute-only. It does not become a trusted
detection path until (a) the existing validation gate is satisfied on real
imagery and (b) a temporal equivalent is run on real video with ground truth.
The build below produces a measurable prototype, not a trusted runtime.

## Build order within this piece

1. Vendor `vsa.py` (verbatim) + a smoke test that it imports and reproduces a
   known `cosine_matrix` / `AssociativeMemory` result.
2. `synth_video.py` + ground-truth correctness tests (no torch).
3. `motion.py` proposer + tests (no torch).
4. `temporal.py` feature encoding + `TrackManager` (associate / novelty /
   lifecycle) with fixture-HV unit tests (no torch).
5. `temporal_eval.py` synthetic accuracy report (compute panel deferred); run on synthetic
   video.
6. `track_video.py` / `--video` mode wiring the full loop (integration; needs
   SAM + bank).

Each step is independently testable; steps 1–4 need neither SAM nor real video.
