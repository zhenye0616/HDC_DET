# Validation Gate — Design

**Date:** 2026-06-17
**Status:** Approved (brainstorming session)
**Implements:** §3 of `2026-06-15-northstar-architecture-design.md` (build-order
step 1). Also the measurement substrate for the §1 super-resolution shape-leak
guardrail.

## Purpose

Run the live detection path (SAM → `normalize_mask` → RFF encode → bank query)
over a **labeled** dataset, **keep the scores**, and report how well
true-target scores separate from distractor scores. Output is a metrics report,
recommended thresholds, and a systematic false-positive list.

Today the verification in `make_demo_scenes.verify_scenes()` already runs this
exact path over labeled scenes — but it reduces each scene to a pass/fail band
check and discards the numbers. The gate keeps the numbers and turns them into
distributions, behind a dataset interface that real imagery plugs into later.

**Authority: report-only.** The harness never edits `hdc.py`. The frozen
constants `STRICT_THRESHOLD` / `LOOSE_THRESHOLD` stay deliberate human policy;
the gate only *recommends*. (Decided during brainstorming over the alternatives
of writing a config file or auto-tuning in place.)

## Honest scope caveat

The repo currently holds only synthetic/composited imagery (`renders/` and the
`demo_scenes/` composites — renders on procedural skies + procedural birds).
On that data the gate validates the **pipeline and calibration mechanics**, not
the synthetic→real gap that §3 names as the dominant risk: targets and bank
share the same 3D-render source, so high target scores partly just confirm the
renderer matches itself. The gate's headline claim — "scores mean something on
real imagery" — only becomes true once the real-image adapter is fed real
photographs. The design is built **real-ready** so that day is a data drop, not
a rewrite.

## Components

### 1. Dataset interface — `LabeledFrame`

A frame plus ground-truth regions. Each region is tagged `target` (with optional
`airframe` and `pose`) or `distractor`; pixels in no region are background.

Each `LabeledFrame` also carries the **SAM segment-quality policy** to apply
when running it (`pred_iou`, `stability`) — these are an environment-policy knob
per CLAUDE.md (strict 0.88/0.92 vs lenient 0.70/0.85), not a constant, so they
travel with the frame. The other SAM generator settings (`points_per_side=32`,
`min_mask_region_area=0`, matching `make_demo_scenes.py:269-271` and
`detect.py`) stay **fixed wrapper constants** in `score_frame`, not policy:

```
LabeledFrame:
  image:   np.ndarray (H, W, 3) uint8 RGB
  regions: list of { bbox: (x, y, w, h), label: "target"|"distractor",
                     airframe?: str, pose?: (yaw, pitch, roll) }
  sam:     { pred_iou: float, stability: float }
  source:  str   # scene name or filename, for traceability
```

Two adapters produce identical `LabeledFrame`s:

- **Synthetic adapter** — reuses the `SCENES` roster from `make_demo_scenes.py`.
  Requires a small refactor: `build_scene()` today returns `(img,
  drone_bboxes)` and **discards** the bird boxes that `draw_birds()` already
  returns (`make_demo_scenes.py:227-243`, `:108-130`). It is changed to return
  `(img, drone_bboxes, bird_bboxes)`; `verify_scenes()` updated to match
  (it ignores the third value). Then drone bboxes become `target` regions
  (carrying their known pose), bird bboxes become `distractor` regions, and the
  per-scene `sliders` populate `sam`. No new *generation* logic.
- **Real adapter** — reads a directory of images plus a `labels.json` sidecar.
  SAM policy may be set per-file or default from CLI flags:
  ```json
  [ { "file": "frame001.png",
      "sam": { "pred_iou": 0.88, "stability": 0.92 },
      "regions": [ { "bbox": [x, y, w, h], "label": "target",
                     "airframe": "shahed-136" },
                   { "bbox": [x, y, w, h], "label": "distractor" } ] } ]
  ```
  This is the seam that lets real imagery enter the gate unchanged.

### 2. Shared eval-core (the refactor)

Extract from `verify_scenes()` the per-frame measurement loop into reusable
functions so the gate and the demo-scene gate share a single code path (no drift
— consistent with the project's bit-identical discipline). It is split into a
**pure, torch-free** assignment/scoring step and a thin SAM-running wrapper, so
the pure part is unit-testable without loading models (see §6):

```
# pure — no torch/SAM import; takes already-produced segments + a score fn
score_segments(segments, regions, score_fn) ->
    list of { bbox, score,
              assigned: "target"|"distractor"|"background",
              region_idx: int | None }
    # segments: list of { mask, bbox } from any source
    # regions:  the LabeledFrame regions (targets AND distractors)
    # score_fn: mask -> float | None continuous score (injected; see below).
    #           None (empty/degenerate mask) → that segment is skipped entirely.

# thin wrapper — runs SAM with the frame's sam policy, then score_segments
score_frame(labeled_frame, sam_model, bank) -> same list
```

- **Raw continuous score, not `Bank.query()`.** `Bank.query()` applies the
  frozen verdict thresholds (`hdc.py:72-88`); the gate needs the *raw* score so
  it can sweep thresholds itself. The score is the exact expression
  `verify_scenes()` uses today — `(bank.M @ bank.encoder.encode(normalize_mask(
  mask))[0]).max()` (`make_demo_scenes.py:283`). To keep one definition without
  losing `Bank.query()`'s pose readout, add a shared internal helper
  `Bank._score_and_index(mask) -> (score, idx) | None` in `hdc.py` (normalize →
  encode → argmax; `None` for an empty/degenerate mask). Then `Bank.score(mask)
  -> float | None` unwraps the score for `score_fn`, and `Bank.query()` keeps
  using `idx` for `self.poses[idx]` and applies the frozen verdict thresholds as
  today (`hdc.py:72-88`). No new constants, no threshold logic in the helper.
- **Segment filtering** uses the existing area gates `MIN_AREA` / `MAX_FRAC`
  (`make_demo_scenes.py:246`, `:277-279`).
- **Assignment rule** (named precisely to prevent drift): a segment is assigned
  to a labeled region when `bbox_iou(seg_bbox, region_bbox) >= IOU_HIT` (0.30)
  **or** at least 80% of the segment-bbox *area* lies inside the region bbox
  (the containment test at `make_demo_scenes.py:289-294`). A segment matching no
  region is `background`. On overlap with multiple regions, the highest-IoU
  region wins.

`make_demo_scenes.verify_scenes()` is refactored to call this core and apply its
pass/fail bands on top; its observable behavior is unchanged (verified by
re-running the demo-scene gate — build step 1 below).

### 3. `validate.py` — aggregation

Runs the eval-core over every `LabeledFrame` in the dataset and aggregates:

- **Target distribution** — for each `target` region, the score of its
  max-scoring assigned segment (assigned `target`, `region_idx` = that target,
  taking the max where several segments match one target). A
  target with no matching segment is a **missed target** — a *segmentation*
  failure, distinct from a low *score*. The two are tracked separately but
  **both count as false negatives for operational recall** (see metrics), so the
  gate never overstates detector performance by hiding segmentation misses.
- **Negative-observation unit (one definition, used everywhere).** A negative
  observation is: **one** segment per `distractor` region — its single
  max-scoring assigned segment — **plus** each `background` segment (matching no
  labeled region). This same set of negatives is used for the distractor
  distribution, ROC-AUC, FPR, threshold recommendation, and the FP list; each
  negative keeps its segment bbox + source frame for reporting. (Choosing the
  per-distractor max, rather than every distractor segment, prevents one labeled
  distractor that fragments into many SAM segments from dominating the
  denominator.)
- **Distractor distribution** — the scores of those negative observations.
- **Metrics** —
  - ROC-AUC over the target-vs-distractor score sets (computed on segmented
    targets; the missed-target count is reported alongside so AUC is never read
    in isolation).
  - **Operational recall** at the current strict and loose thresholds =
    (targets whose best segment scores ≥ threshold) / (all target regions,
    *including* missed targets in the denominator). Also reported split out:
    **segmentation recall** (targets that produced any segment) and
    **score recall | segmented** (of segmented targets, fraction ≥ threshold).
  - **Distractor false-positive rate** in each band = negative observations
    (as defined above) scoring in the band, over the total number of negative
    observations.
- **Recommended thresholds (report-only)** — strict and loose are recommended by
  *different* criteria, preserving their band semantics rather than collapsing
  both to one number:
  - **strict** — the smallest cutoff achieving a target distractor
    false-positive rate (default ≤1%, override `--target-fpr`): a high-precision
    "airframe of interest" line.
  - **loose** — the largest cutoff retaining a target operational-recall floor
    (default ≥95%, override `--target-recall`): a high-recall "track & re-query"
    line.
  - the **Youden-J optimum** is also reported as a reference point. All shown
    alongside the current 0.78 / 0.48 so the delta is explicit.
- **Systematic false-positive list** — the negative observations in the
  loose-or-better band, sorted by score, each with its source frame and bbox so
  a human can see *what* is being confused for a drone.

### 4. Outputs

Written under `validation/`:

- printed summary table (stdout)
- `report.json` — machine-readable distributions, metrics, recommended
  thresholds, false-positive list
- `report.md` — human summary
- `score_hist.png` — target vs distractor histograms with current and
  recommended cutoffs drawn in
- `roc.png` — ROC curve with the operating points marked

### 5. CLI

```
uv run python validate.py --dataset synthetic            # uses the SCENES roster
uv run python validate.py --dataset real --dir <d> --labels <labels.json>
    [--device mps|cpu] [--out validation]
    [--pred-iou 0.88] [--stability 0.92]   # default SAM policy for frames
                                            # whose labels.json omits `sam`
    [--target-fpr 0.01]      # strict-threshold recommendation criterion
    [--target-recall 0.95]   # loose-threshold recommendation criterion
```

(The synthetic dataset carries SAM policy per scene via the existing `sliders`,
so `--pred-iou` / `--stability` apply only to the real dataset's unspecified
frames.)

### 6. Tests

Pure-helper unit tests, **no top-level torch/SAM import** (matches the existing
`tests/` pattern, where SAM/torch stay local to `verify_scenes`,
`make_demo_scenes.py:249-257`). The pure `score_segments` is testable directly
because segments and the score function are **injected** — tests pass fake
segments (hand-built `{mask, bbox}` dicts) and a fake `score_fn` (a dict/lambda),
no model load. Covered: `score_segments` assignment (IoU vs containment, the
multi-region tie-break, background classification), metric math (AUC, the three
recall variants, FPR with stated denominators) on synthetic score arrays,
threshold recommendation (strict-by-FPR, loose-by-recall), and `labels.json`
parsing/validation. The `score_frame` wrapper and SAM remain exercised by the
existing demo-scene gate, not by unit tests.

## SR-ready (bonus, serves the §1 guardrail)

Because measurement is dataset-driven, the same harness later evaluates the
super-resolution front end: run a hard-target dataset through the gate with and
without SR and compare the two reports. If SR raises true-target scores without
inflating distractor scores, it earns trust; if distractor scores rise, the
shape-leak guardrail has caught a hallucinating SR model. No new harness needed.

## Invariants preserved (from CLAUDE.md)

- One frozen encoder; `normalize_mask` bit-identical — the gate calls the same
  `hdc` functions, never reimplements them.
- The gate reads scores; it does not change `SEED` / `GAMMA` / `DIM` or the
  thresholds.
- Shape only — the gate measures the existing representation; it adds no color,
  texture, or background signal.

## Non-goals

- No auto-tuning or in-place edits to `hdc.py`.
- No new distractor/scene *generation* beyond what `make_demo_scenes.py`
  already produces (the harness *measures*; it does not expand the synthetic
  set — that was an explicitly deselected option).
- No tracker, multi-airframe, or Stage 3 work — those are separate build-order
  steps.

## Build order within this piece

1. Add `Bank._score_and_index(mask)` + `Bank.score(mask)` to `hdc.py` (raw
   continuous score, no thresholds); route **every current raw-score call site**
   through the shared helper so there is one definition — `Bank.query()` (for
   pose), the demo gate (`make_demo_scenes.py:283`), `app.py:53`, and
   `detect.py` (all numerically identical to the existing
   `(BANK.M @ encode(v)[0]).max()`).
2. Extract the pure `score_segments` + thin `score_frame` wrapper; re-point
   `verify_scenes()` at them; refactor `build_scene()` to also return bird
   bboxes. Verify the demo-scene gate still passes (`make_demo_scenes.py`).
3. `LabeledFrame` + synthetic adapter (consumes `SCENES`, populates `sam`).
4. `validate.py` aggregation + report/plot outputs, run on the synthetic set.
5. Real adapter + `labels.json` schema (no real data required to land the code).
6. Tests for the pure helpers (injected fakes — no torch/SAM).
