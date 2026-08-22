# T-72 Runtime Interpretability Qualification and Implementation Plan

> **Status (2026-08-22): Historical execution record.** The display-only demo
> lane was implemented, audited, and then leaned back to one explicitly
> unqualified projected `barrel_tip`. The all-point runtime mode and legacy
> pose fallback described later in this document have been retired. Tasks 0-4
> were never executed, so this plan does not establish real-footage keypoint
> accuracy. Do not execute it as current instructions; see
> `docs/NEXT_SPRINT_POINT_LOCK.md` for the successor automatic, no-training
> point-acquisition sprint.
>
> **Execution contract:** This plan is self-contained. The previously named
> `superpowers:subagent-driven-development` and
> `superpowers:executing-plans` skills are not installed here and are not
> prerequisites. Execute one task at a time in the isolated worktree created
> by Task 0. Stop at every decision gate.

## Product outcome

Give the operator useful T-72 interpretability during runtime: when the HDC
bank matches a tracked silhouette, draw a defensible barrel-tip overlay and
explain which pose provenance produced it. The overlay is an
explainer only. It must never create, strengthen, weaken, or revoke identity,
the per-frame verdict, temporal confirmation, or SAM tracking.

The benchmark is a release gate, not the product. It tests one fixed candidate:

1. Keep the unrestricted full-bank top-1 row as the identity result.
2. If that row satisfies the locked first-hand T-72 provenance predicate,
   reuse its pose for display.
3. Otherwise, independently choose the highest-scoring row satisfying that
   predicate for display only.
4. Place the annotated barrel points for that display pose on the exact
   silhouette HDC scored.
5. Abstain honestly when the silhouette, pose, or coordinate space cannot
   support a point.

Only preregistered paired real-footage evidence may authorize a production
promotion or accuracy claim. The requested local demo may wire the fixed
candidate first, provided isolation, status, and smoke-test checks below pass
and the output is labeled unqualified demo behavior.

## Active demo execution lane

This lane deliberately omits corpus immutability machinery, statistical
bootstrap gates, new-site annotation, packaging, merging, and production docs.
It keeps the correctness properties that matter in a demo: identity/display
separation, first-hand pose provenance, explicit abstention, frame-coordinate
safety, and tests proving the overlay cannot affect detection.

### D0 — Preserve the dirty workspace

- Record the pre-edit status/diff for the exact target files.
- Edit only `src/hdc_det/partpoints.py`, `src/hdc_det/pipeline.py`, the console,
  runtime packer's T-72 static-artifact list if needed, and new/focused tests.
  Preserve all unrelated existing changes.
- Do not stash, reset, clean, stage, or commit.

### D1 — Implement display selection and explanation status

- Add the Task 5 APIs using the pinned T-72 predicate and supplied annotation.
- Qualify only `barrel_tip`.
- Preserve permissive fallback for metadata-free legacy fixtures; a valid
  mixed T-72 bank always prefers the best first-hand row.
- Return explicit status records instead of collapsing every failure to
  `None`.

### D2 — Wire the runtime explainer

- Fix identity fields first, then run display selection.
- `REJECT` may retain a point as `LOW-EVIDENCE SHAPE EXPLANATION`; it never
  changes or newly asserts identity. Its serialized point must also be
  downgraded to `identified: false`, name `barrel_like_tip`, part `SHAPE`, and
  label `BARREL-LIKE TIP`, so non-UI consumers cannot mistake the annotation
  for an affirmative T-72 feature claim.
  Temporal confirmation remains separate.
- A refined crop mask draws nothing and reports
  `refined_coordinates_unsupported`.
- Serialize display pose/provenance only inside `part_points`; never overwrite
  segment identity `pose`.
- Show a compact console provenance/withheld label if the existing UI can be
  changed without disturbing unrelated work.
- Include the pinned T-72 annotation sidecar in `pack_runtime.py`; a packaged
  demo must not silently lose the explainer while retaining the bank.

### D3 — Verify behavior

Run the new selector/placement/pipeline tests, the existing part-point tests,
the unchanged isolation test, relevant serializer/server/console tests, then
the full suite. The mixed-bank fixture must prove an estimated identity winner
and a different first-hand display winner coexist while all identity fields
remain identical.

### D4 — Produce one runnable demo

Run `t72_pier_close20s.mp4` with bank `t72_v1`, sampled-row 0, processed seed
box `501 421 704 512`, 6 FPS, and long side 1024. Write to
`footage/runs/t72_runtime_interpretability_demo/`. Set
`HDC_PART_POINTS=1` and `HDC_PART_STRICT_POSE=1` for the run so no legacy
metadata-free fallback can appear in this first-hand T-72 demonstration.
Verify from the run JSON:

- at least one placed `barrel_tip` exists;
- every placed point has finite in-frame coordinates and display provenance;
- no refined-crop row draws a point, and any `REJECT` point is visibly labeled
  low-evidence rather than identified in both JSON and the console;
- identity `pose` remains separate from `part_points.display_pose`;
- withheld statuses are present when applicable.

This completes the requested demo. Tasks 0-4 below are retained as a future
qualification protocol, not as blockers for the local demonstration.

### Demo completion record — 2026-08-19

The active lane is complete locally under
`footage/runs/t72_runtime_interpretability_demo/` with
`HDC_PART_POINTS=1` and `HDC_PART_STRICT_POSE=1`:

- 120/120 sampled frames were scored; the temporal result is `MATCH_FAMILY`
  with `confirmed: true`, 114 `MATCH_LOOSE`, and 6 `MATCH_STRICT` frames;
- 118 frames place one finite in-frame `barrel_tip`; 2 explicitly report
  `missing_barrel_tip`; no frame uses fallback provenance;
- all 120 display selections are `identity_first_hand` for this clip, so the
  identity and display fields remain separately serialized but have equal pose
  values here; mixed-bank tests separately prove `best_first_hand` can differ
  without changing identity;
- no frame entered refined crop coordinates and no frame was `REJECT`; focused
  tests cover both abstention and the structurally downgraded REJECT payload;
- the generated `run.json`, 120 frame artifacts, and `out.mp4` passed the D4
  validation, and the actual placed/withheld records passed through the console
  view-model harness;
- an additional strict smoke run at
  `footage/runs/t72_runtime_interpretability_demo_drive/` exercised the target
  branch on real frames: 16 estimated real-memory identity winners all used
  `best_first_hand`, 7 had a different serialized display pose, 34 frames
  placed the tip, 84 explicitly abstained for orientation ambiguity, 2 reported
  a missing visible tip, and none used fallback provenance;
- the full repository suite passes: 557 tests.

The production qualification tasks below remain intentionally unexecuted and
must not be inferred from this demo result.

## Current behavior and defect under test

Today `Bank.query_with_index()` selects one unrestricted top-1 memory. The
pipeline fixes that row's score, verdict, pose, and memory index, then
`partpoints.place_safe()` uses the same pose to look up baked mesh anchors and
map them through the live mask's canonical 64 x 64 geometry. There is no
descriptor-level point matching, correspondence search, interpolation, or
optical flow.

The T-72 bank contains both first-hand render poses and real memories whose
pose is second-hand/estimated. Both provenance classes currently drive the
overlay identically. The hypothesis is that an estimated real-memory winner
can identify the tank correctly while supplying a worse pose for barrel-point
display. A raw `known` versus `estimated` cohort comparison cannot establish
that cause because view, scale, and mask quality differ between cohorts. The
primary test is therefore paired: evaluate the current identity pose and the
fixed best-known display pose on every same locked frame.

## Claim boundary

- This qualifies a display-only T-72 barrel explanation on two view/scale
  regimes from one new recording session. It is descriptive evidence for that
  session, not a claim of multi-site or multi-vehicle generality.
- Ground truth is proposed from the frozen silhouette and reviewed on frozen
  RGB before any bank result is shown. Reviewers may correct a proposal on the
  visible muzzle. The GT tooling must not read the bank, pose, annotation
  sidecar, or evaluator output.
- The benchmark measures visible 2-D muzzle placement. It does not validate
  hidden/interior anchors, 3-D pose accuracy, or wheel identity.
- The shipped runtime remains exactly SAM2 video propagation followed by HDC
  bank identity. The added query is display-only and happens after all
  decision-bearing fields are fixed.

## Non-negotiable invariants

- Scope is T-72 only. Never add T-72 rows to
  `footage/eval_corpus/manifest.csv`; that corpus is shared by Shahed bank
  evaluation and has no target-class discriminator.
- `tests/test_partpoints_isolation.py` must pass **unchanged**. Do not edit it.
- Join all artifacts on `(clip_id, clip-native frame index)`, exactly the
  builder manifest's `frame` and runtime record's `index`; never join on list
  or sheet position. Also record source PTS for traceability, but do not use it
  as the join key.
- The unrestricted identity query remains authoritative. A display query may
  not overwrite `score`, `verdict`, `pose`, `memory_index`, tracked identity,
  or temporal state.
- Bank encoder constants and `data/banks/t72_v1.npz` are frozen.
- All measurements read immutable, hash-verified masks and processed RGB.
  Evaluation never re-runs SAM2.
- Every sampled frame appears in the frame funnel, including empty masks,
  area-gated masks, refinement, missing poses, ambiguity blocks, invisible
  tips, and placed points. Abstention never disappears from a denominator.
- A refined mask currently lives in an upscaled crop coordinate space. Until
  an explicit inverse transform exists, runtime must withhold feature points
  on refined masks and report the reason. Never serialize crop coordinates as
  frame coordinates.
- The qualified runtime output is `barrel_tip` only. `barrel_mid` and
  `barrel_base` remain unqualified by this real-footage GT and must not be
  promoted under this plan.
- A per-frame `REJECT` does not revoke a latched track identity. The overlay may
  remain as a shape explanation, but the UI must label its current HDC evidence
  as low and must not present the point as a new identity decision. The JSON
  payload must independently enforce that boundary: each REJECT-frame point is
  `identified: false`, named `barrel_like_tip`, assigned to `SHAPE`, labeled
  `BARREL-LIKE TIP`, and the enclosing `part_points` record carries
  `evidence: "low"`.
- Run the focused tests for each task and the full suite before any runtime
  change is considered complete.

## Fixed paths and artifact names

Use these names consistently:

```text
data/evaluation/t72_keypoint_real_v1/config.json
footage/keypoint_corpora/t72_keypoint_real_v1/
  corpus.lock.json
  manifest.csv
  frames.jsonl
  clips/<clip_id>.json
  frames/<clip_id>/f<frame>.png
  masks/<clip_id>/f<frame>.png
  match_masks/<clip_id>/f<frame>.png
data/annotations/gt/t72_keypoint_real_v1/
  <clip_id>.review.json
  <clip_id>.barrel.json
  <clip_id>.sheet.png
  inputs.lock.json
footage/runs/t72_keypoint_real_v1/
  offline_rows.jsonl
  offline_report.json
  OFFLINE_REPORT.md
  runtime_parity.json
  report.json
  REPORT.md
```

`footage/keypoint_corpora/` is local bulk data and gets its own exact
`.gitignore` entry. Existing MP4 ignore rules continue to cover source and cut
clips; do not claim that all of `footage/` is ignored.

All JSON, JSONL, CSV, Markdown, and contact-sheet writers use a same-directory
temporary file, flush and `fsync`, then `os.replace`. The corpus is assembled
in a sibling temporary directory on the same filesystem and atomically
published only after validation. The final `v1` directory must not already
exist. Any changed rerun uses `v2`; no tool deletes or replaces a published
campaign.

No task commits automatically. At a checkpoint, show the exact changed and
untracked paths, run `git diff --check`, and wait for explicit commit
authorization. If authorized, stage only the task's enumerated files, inspect
`git diff --cached --name-only` and `git diff --cached --check`, then commit.
Never stage a directory or absorb pre-existing work.

---

## Task 0: Establish and pin the prerequisite baseline — hard gate

### Why this gate exists

As audited on 2026-08-19, branch `northstar-vision` is at
`f26e5f4f592b7c7e5fb6c376c9abe0bec29ae69c` with 148 dirty paths. Several
required files exist only as untracked working-tree state, while
`pipeline.py`, `CLAUDE.md`, `pyproject.toml`, and `uv.lock` already contain
other work. A clean checkout of that HEAD cannot execute this plan, and the
benchmark must not silently commit or discard those changes.

### Required baseline content

The repository owner must first audit and intentionally land the active code,
test, and packaging prerequisites, including:

- `src/hdc_det/partpoints.py`, `pipeline.py`, `refine.py`, `hdc.py`,
  `framesource.py`, `evalcore.py`, and `trackio.py`
- `tests/test_partpoints.py`, `tests/test_partpoints_isolation.py`, and
  `tests/test_eval_corpus.py`
- `tools/build_eval_corpus.py`
- the src-layout/dependency state in `pyproject.toml` and `uv.lock`
- `footage/README.md`

The isolated worktree must also have these immutable inputs at the configured
paths: `data/banks/t72_v1.npz`, `data/banks/t72_v1.manifest.csv`,
`data/annotations/t72_v1.points.json`, and
`data/renders_t72/manifest.csv`. The repository owner decides whether they are
tracked, LFS-managed, or explicitly installed local artifacts; this plan does
not auto-add a 38 MB bank or alter ignore policy to hide it. In every case the
hash/provenance preflight below is mandatory.

Do not stash, reset, clean, or auto-commit the current 148 paths as part of
this benchmark.

### Baseline procedure

- [ ] Record the prerequisite commit as `BASELINE_SHA`.
- [ ] Require `git status --porcelain=v1` to print nothing in the source tree.
- [ ] Confirm every required code/test/tool path exists in `BASELINE_SHA`, not
      merely on disk, with `git cat-file -e "$BASELINE_SHA:<path>"`.
- [ ] Install or copy the four immutable inputs into the isolated worktree by
      an owner-approved method and verify they do not introduce unexplained
      working-tree entries.
- [ ] Create a new isolated worktree and branch from exactly `BASELINE_SHA`.
- [ ] In that worktree, require a clean tracked tree and an empty staged diff.
- [ ] Run:

```bash
uv sync --frozen
uv run python -m pytest \
  tests/test_partpoints.py \
  tests/test_partpoints_isolation.py \
  tests/test_eval_corpus.py -q
uv run python -m pytest
```

Stop if any check fails. Do not reinterpret a baseline failure as a benchmark
failure.

### Pin the already-verified inputs

The campaign config must contain these exact SHA-256 values:

```text
source video  c1429d870e2575e315346aba117d551c0470460bc7c4102096e0a5d21054f002
T-72 bank     e01f55f285b1fc1a90011307c7e0e074ed90ee4a5d8bbea736312948b2f3f285
bank manifest fb6def6dff788df0edde5eea73be082e7d3877ac0e5aaf795bb92d3abf24dd96
sidecar       35e189b74432bdd9d7c38979a32184abcc00aa5d58102227050aa5f7856452c5
render manifest 6ba4e563364183212bbfb2df401523c47878b158bee5c2e7b0f64882167e5b6c
```

A mismatch is a hard stop, not permission to update the expected hash.

### Required provenance preflight

The pinned bank has a known legacy metadata defect: all 2,236 rows currently
carry `class_id == "shahed_136"` and `variant == "shahed_136"`, even though
its render rows, render manifest, mesh, real-source paths, and annotation
sidecar are the T-72 artifacts. Do not use, repair in memory, or silently
reinterpret those two fields in this campaign. Record the anomaly in config,
locks, and the final report.

For display provenance, "first-hand T-72 pose" has one authoritative predicate:

```text
family == "render"
and pose_confidence == "known"
and mesh_id == "t72_sketchfab_glb_a"
and source_group == "render:t72_sketchfab_glb_a"
and memory_id starts with "render:t72_sketchfab_glb_a:"
and the row's exact pose key exists in the locked sidecar
```

Task 0/1 must verify all of the following before corpus generation:

- bank rows: 2,236 total, 2,027 satisfying the predicate, 209 estimated real;
- the bank manifest and loaded bank agree row-for-row on pose, family,
  confidence, mesh, source group, memory ID, and alias count;
- the sidecar has `mesh_id == "t72_sketchfab_glb_a"`, `canon == 64`, and
  `render_manifest_sha256` equal to the pinned render-manifest hash;
- every first-hand row has a sidecar pose key;
- candidate code never filters or labels provenance from `class_id` or
  `variant`.

Any mismatch is a hard stop. If the owner instead fixes/rebuilds the bank
metadata, that is a separate prerequisite change with a new bank hash and a
new campaign version; do not mutate the pinned bank inside this plan.

**Task 0 exit:** a clean isolated worktree at `BASELINE_SHA`, all code
prerequisites tracked, immutable data inputs explicitly installed, focused
tests and full suite green, all five inputs matching their pinned hashes, and
the explicit first-hand-pose predicate validated.

---

## Task 1: Select, configure, freeze, and lock the real-footage corpus

### Files

- Create: `data/evaluation/t72_keypoint_real_v1/config.json`
- Create: `tools/freeze_keypoint_corpus.py`
- Create: `tests/test_freeze_keypoint_corpus.py`
- Modify: `.gitignore`
- Modify: `footage/README.md`
- Produce locally: `footage/keypoint_corpora/t72_keypoint_real_v1/`
- Produce ignored MP4s under `footage/clips/source/` and
  `footage/clips/real/`

### Campaign configuration contract

`config.json` is the only source of campaign choices. Do not leave window
starts or seed boxes in shell variables or prose. Schema version 1 contains:

```json
{
  "schema_version": 1,
  "campaign_id": "t72_keypoint_real_v1",
  "baseline_sha": "<40-hex BASELINE_SHA>",
  "dataset": {
    "target": "t72",
    "label": "pos",
    "domain": "real",
    "group": "t72_range_20250306"
  },
  "source": {
    "path": "footage/clips/source/DJI_20250306125650_0002_W.MP4",
    "sha256": "c1429d870e2575e315346aba117d551c0470460bc7c4102096e0a5d21054f002"
  },
  "windows": [
    {
      "clip_id": "t72_range_a20s",
      "regime": "large_oblique_barrel_protruding",
      "cut_path": "footage/clips/real/t72_range_a20s.mp4",
      "start_s": 0.0,
      "duration_s": 20.0,
      "seed_row": 0,
      "seed_clip_frame": 0,
      "seed_source_pts_s": 0.0,
      "seed_box": [0, 0, 0, 0]
    },
    {
      "clip_id": "t72_range_b20s",
      "regime": "small_near_topdown_barrel_protruding",
      "cut_path": "footage/clips/real/t72_range_b20s.mp4",
      "start_s": 0.0,
      "duration_s": 20.0,
      "seed_row": 0,
      "seed_clip_frame": 0,
      "seed_source_pts_s": 0.0,
      "seed_box": [0, 0, 0, 0]
    }
  ],
  "cut": {"video_codec": "libx264", "crf": 18, "audio": false},
  "sampling": {"fps": 6.0, "max_long_side": 1024},
  "sam": {"hf_model": "facebook/sam2.1-hiera-tiny"},
  "runtime": {
    "min_area": 40,
    "max_frac": 0.5,
    "refine_max_px": 16,
    "refine_loose": 0.60,
    "hdc_strict": 0.70,
    "hdc_loose": 0.50,
    "part_gate": 0.60,
    "part_points_enabled": true,
    "part_strict_pose": false
  },
  "bank": {
    "path": "data/banks/t72_v1.npz",
    "sha256": "e01f55f285b1fc1a90011307c7e0e074ed90ee4a5d8bbea736312948b2f3f285",
    "manifest_path": "data/banks/t72_v1.manifest.csv",
    "manifest_sha256": "fb6def6dff788df0edde5eea73be082e7d3877ac0e5aaf795bb92d3abf24dd96"
  },
  "annotation": {
    "path": "data/annotations/t72_v1.points.json",
    "sha256": "35e189b74432bdd9d7c38979a32184abcc00aa5d58102227050aa5f7856452c5"
  },
  "provenance": {
    "render_manifest_path": "data/renders_t72/manifest.csv",
    "render_manifest_sha256": "6ba4e563364183212bbfb2df401523c47878b158bee5c2e7b0f64882167e5b6c",
    "mesh_id": "t72_sketchfab_glb_a",
    "source_group": "render:t72_sketchfab_glb_a",
    "expected_rows": 2236,
    "expected_first_hand_rows": 2027,
    "expected_estimated_rows": 209,
    "ignored_mislabeled_fields": ["class_id", "variant"]
  },
  "statistics": {
    "canonical_success_px": 3.0,
    "block_seconds": 2.0,
    "bootstrap_repetitions": 10000,
    "rng_seed": 720819
  }
}
```

The shown zero values are schema examples only. `validate-config --locked`
must reject zero-area boxes, overlapping windows, placeholder hashes, a dirty
or mismatched baseline, non-20-second durations, any `seed_row != 0` or
`seed_clip_frame != 0`, and a Window B whose regime does not explicitly
require a silhouette-protruding barrel. Requiring the first sampled row keeps
the existing forward-only corpus builder faithful to runtime for this study;
a later-seed campaign would need the runtime's reverse-then-forward pass.

### Window and seed selection

- [ ] Copy the pinned source into `footage/clips/source/` and verify its hash.
- [ ] Produce a source contact sheet. Timestamp each tile **before** `tile`;
      label source PTS/time, not the selected-output frame number. For example:

```bash
ffmpeg -v error \
  -i footage/clips/source/DJI_20250306125650_0002_W.MP4 \
  -vf "fps=1/5,scale=320:-2,drawtext=text='%{pts\\:hms}':x=8:y=8:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.6,tile=8x4" \
  -frames:v 1 -y /tmp/t72_range_pick.png
```

- [ ] Choose two non-overlapping 20-second windows and record their exact
      source start/end seconds in `config.json`:
  - A: large, oblique/three-quarter, barrel clearly against background.
  - B: smaller and near-top-down, but the barrel must still protrude from the
    silhouette. A barrel wholly over the hull is not gradable by this study.
- [ ] Cut both windows with the exact ffmpeg command recorded in config/clip
      metadata; hash each result.
- [ ] Decode the seed sampled row using `frames_from_video()` on the cut clip at
      the configured FPS and long side. Record the sampled row, the cut clip's
      clip-native frame index, and `source_pts_s = window.start_s + clip_pts_s`.
      Record the full tank box in those processed-frame coordinates.
- [ ] Run `validate-config --locked`; do not freeze until it passes.

### Freezer behavior

`tools/freeze_keypoint_corpus.py` wraps the existing
`tools/build_eval_corpus.py` and always passes the dedicated staging corpus via
`--corpus`, together with the config's fixed `label`, `domain`, and `group`.
It builds both clips in one temporary root. It must never invoke the builder
with its default corpus.

Before invoking the sparse-mask builder, the wrapper independently samples and
losslessly saves every processed RGB frame. It then validates the builder's
mask-only manifest against that complete list. `frames.jsonl` has exactly one
row per sampled frame, whether or not SAM emitted a usable mask. Required
fields are:

```text
clip_id, sampled_row, frame, clip_pts_s, source_pts_s,
frame_path, frame_sha256, width, height,
mask_path|null, mask_sha256|null, raw_area, bbox|null, bbox_long_side,
runtime_area_status, match_mask_path|null, match_mask_sha256|null,
match_source|null, match_coordinate_space|null, refined,
refinement_reason, refined_query_fallback,
freeze_identity_score, freeze_identity_verdict, freeze_identity_pose,
freeze_identity_index
```

Here `frame` is always the cut clip's native index produced by
`frames_from_video()` and is the join key used by the builder and runtime.
`source_pts_s` is provenance only.

After raw freeze, the wrapper reproduces the baseline runtime's complete
area/refinement/query-fallback branch using the pinned bank and resolved
environment. It persists the **exact final silhouette HDC scored** under
`match_masks/`, including an upscaled refined crop when applicable. The row
records whether the refined query survived or fell back to raw SAM, plus
`match_coordinate_space = "frame" | "upscaled_crop"`. This postpass must not
alter the raw mask or RGB artifacts, and GT tooling is forbidden from using
its bank result.

The wrapper validates uniqueness of `(clip_id, frame)`, clip-native-index agreement
between RGB and manifest rows, raw frame/mask dimensions, match-mask dimensions
consistent with its coordinate-space tag, PNG mode, clip membership, and that
all referenced paths remain inside the staging root.

`corpus.lock.json` binds:

- schema and campaign IDs plus `BASELINE_SHA`;
- source and cut paths/hashes, exact source start/end, and cut commands;
- seed row, clip-native frame, source PTS, processed box, FPS, max long side;
- requested SAM model and resolved revision/checkpoint identity when
  discoverable; the frozen mask hashes remain authoritative;
- device and resolved `MIN_AREA`, `MAX_FRAC`, `HDC_REFINE_MAX_PX`,
  `HDC_REFINE_LOOSE`, `HDC_STRICT`, `HDC_LOOSE`, `HDC_PART_GATE`,
  `HDC_PART_POINTS`, and `HDC_PART_STRICT_POSE`; this campaign requires part
  points enabled and records strict-pose mode even though the validated mixed
  T-72 bank makes its candidate outcome invariant;
- bank, bank-manifest, render-manifest, sidecar hashes and the validated
  first-hand predicate/counts, including the quarantined class-label anomaly;
- hashes of `uv.lock`, config, generator code, manifest, `frames.jsonl`, both
  clip metadata files, every RGB frame, every raw mask, and every final match
  mask;
- generating Git SHA and a required `dirty: false` flag.

Only after every check passes may the wrapper atomically rename staging to
`footage/keypoint_corpora/t72_keypoint_real_v1/`. A `verify` subcommand
recomputes all hashes and fails closed.

`verify` also imports the live constants and fails if any resolved area,
refinement, HDC, or part-point gate differs from the lock. Corpus generation,
offline evaluation, runtime parity, and latency measurement all invoke this
environment check before work begins.

### Tests and execution

- [ ] Write tests first for config rejection, path containment, one-row-per-
      sampled-frame coverage, missing-mask rows, duplicate native indices,
      raw/refined/fallback match-mask freezing, coordinate-space tags, bank /
      sidecar / first-hand-predicate validation, environment mismatch, hash
      mismatch, refusal to overwrite, and atomic publish cleanup. Mock
      propagation; unit tests must not load SAM2.
- [ ] Implement until this passes:

```bash
uv run python -m pytest tests/test_freeze_keypoint_corpus.py \
  tests/test_eval_corpus.py -q
```

- [ ] Freeze once, then verify:

```bash
uv run python tools/freeze_keypoint_corpus.py build \
  --config data/evaluation/t72_keypoint_real_v1/config.json \
  --output footage/keypoint_corpora/t72_keypoint_real_v1
uv run python tools/freeze_keypoint_corpus.py verify \
  --corpus footage/keypoint_corpora/t72_keypoint_real_v1
```

- [ ] Inspect an RGB contact sheet with mask contours, clip-native frame IDs, and
      statuses for both clips. If either track is mostly off-target, discard
      this unpublished campaign, change the config/version, and freeze anew.
- [ ] Add the two exact windows/seed boxes and campaign path to
      `footage/README.md`.

**Task 1 exit:** an immutable, dedicated, verified two-clip corpus; no T-72
rows in `footage/eval_corpus`; and a complete sampled-frame funnel.

---

## Task 2: Implement the bank-independent barrel-tip proposal extractor

### Files

- Create: `tools/barrel_tip.py`
- Create: `tests/test_barrel_tip.py`

### API and dependency contract

```python
def canonical_geometry(mask: np.ndarray) -> dict | None: ...
def to_canonical(point: tuple[float, float], geometry: dict) -> tuple[float, float]: ...
def from_canonical(point: tuple[float, float], geometry: dict) -> tuple[float, float]: ...
def canonical_mask(mask: np.ndarray, geometry: dict) -> np.ndarray: ...
def thin_structure(canon_mask: np.ndarray, radius: int = 2) -> np.ndarray: ...
def barrel_tip(mask: np.ndarray, radius: int = 2,
               min_area: int = 8) -> tuple[float, float] | None: ...
```

This module must not import anything from `hdc_det`, nor read a bank, pose,
sidecar, manifest provenance, or evaluator result. It independently implements
the inclusive-bbox, aspect-preserving 64 x 64 normalization used for the
proposal and validates the affine against hand-computed fixtures. This avoids
automatically sharing a production coordinate bug with the yardstick.

Algorithm:

1. Convert the non-empty mask's inclusive bbox to a centered 64 x 64 binary
   canonical mask using bilinear resize and `>127` thresholding.
2. Compute `opened = binary_opening(canon, disk(radius))` and
   `residual = canon & ~opened`.
3. Label residual components. Ignore every component smaller than `min_area`.
4. Select the largest qualifying thin component; choose its pixel farthest
   from the opened body's center of mass.
5. Map that canonical pixel back to image coordinates. Return `None` for an
   empty mask, missing opened body, or no qualifying component.

The extractor is a proposal mechanism, not unquestioned ground truth. Human
review in Task 3 handles an antenna, tow cable, background spur, lost barrel,
or canonical quantization error.

### Required tests

- [ ] Horizontal hull-plus-barrel isolates the barrel and finds its far tip.
- [ ] A bare hull returns `None`. For the morphology diagnostic, assert that
      the **largest connected residual component** is `< min_area`; do not
      assert total residual pixels `< 8`. Disk opening leaves four harmless
      three-pixel corners (12 pixels total).
- [ ] Empty mask returns `None`.
- [ ] A disconnected four-pixel speck does not become a tip.
- [ ] Four-times scale preserves the physical tip within canonical
      quantization tolerance.
- [ ] Translation shifts the returned point by the same amount.
- [ ] Left-facing and vertical synthetic barrels choose the far endpoint, not
      a hard-coded rightmost point.
- [ ] AST/import audit proves the module has no `hdc_det`, bank, pose, or
      sidecar dependency.

That is eight behavioral groups; keep the test count/report accurate.

```bash
uv run python -m pytest tests/test_barrel_tip.py -q
```

**Task 2 exit:** all eight groups pass, including the corrected bare-hull
component assertion, and the extractor is statically bank/pose-independent.

---

## Task 3: Propose, blindly review, finalize, and lock barrel ground truth

### Files

- Create: `tools/label_barrel_gt.py`
- Create: `tests/test_label_barrel_gt.py`
- Produce: `data/annotations/gt/t72_keypoint_real_v1/*`

### Workflow

The tool has `propose`, `review`, `finalize`, and `verify` subcommands.

`propose` verifies `corpus.lock.json`, iterates **every** `frames.jsonl` row,
and writes an initial review record with `review_status: "pending"`. It emits a
contact sheet whose tiles show the frozen RGB crop with context, clip-native
frame ID, raw SAM contour, a refinement-candidate status/inset when one exists,
and the proposed muzzle crosshair. A crop-space refinement is never overlaid as
if it were in frame coordinates. The tool must not call the bank to decide
refined-query fallback, and it never shows current or candidate part-point
output.

`review` starts a resumable local review page on `127.0.0.1` using the already
pinned FastAPI/Uvicorn dependencies. Do not use OpenCV HighGUI: the project
ships `opencv-python-headless`. The page draws the frozen RGB and raw-mask /
proposal overlays on a browser canvas and supports:

- `a`: accept the proposal as the visible muzzle;
- canvas click then `c`: store a corrected visible-muzzle coordinate;
- `r`: reject a non-barrel proposal;
- `n`: mark muzzle not visible/occluded;
- `u`: mark blur or geometry ungradable;
- `q`: atomically save and resume later.

The review server binds loopback only, makes no network requests, serves only
hash-allowlisted campaign files, rejects paths from the client, and writes
decisions through a tested state-machine API. Unit tests use FastAPI's test
client; no GUI is required in CI.

The review service receives an allowlisted projection only:
`clip_id`, `frame`, RGB path/hash, raw-mask path/hash, raw bbox/status, proposal,
and review state. It must never serialize `freeze_identity_*`, final-match
identity fields, display eligibility, bank metadata, or candidate fields to
the browser. Test the HTTP payload keys, not merely the Python imports.

The reviewer must see every sampled frame, including missing masks and missing
proposals, so a visible muzzle missed by morphology can be corrected rather
than silently dropped. The review UI must not import or load the bank,
sidecar, baseline predictions, candidate predictions, or offline report.

Each reviewed frame records:

```json
{
  "clip_id": "t72_range_a20s",
  "frame": 150,
  "frame_sha256": "...",
  "mask_sha256": "... or null",
  "runtime_status": "eligible",
  "proposal_tip": [421.3, 188.7],
  "review_status": "accepted",
  "tip": [421.3, 188.7],
  "reason": null
}
```

Allowed review states are `accepted`, `corrected`, `rejected`, `not_visible`,
and `ungradable`. `accepted` must preserve the proposal; `corrected` requires a
finite in-frame clicked point and reason; the other states require `tip: null`
and a reason. `pending` is never evaluable.

`finalize` requires reviewer ID, explicit-offset review timestamp, extractor
parameters, corpus-lock hash, per-frame RGB/mask hashes, and a bias note. It
rejects duplicates, unknown clip-native frames, out-of-frame tips, pending rows,
and any hash mismatch. It writes one `<clip_id>.barrel.json` per clip.

After both files finalize, create `inputs.lock.json`. It binds
`BASELINE_SHA`, the config and corpus-lock hashes, source/cut/mask/frame hashes,
final match-mask hashes, bank and bank-manifest hashes, render-manifest hash,
sidecar hash, resolved runtime configuration, both GT hashes, reviewer
metadata, and GT tool hash. The evaluator verifies this lock before loading a
bank or mask.

### Evidence minima

Report the entire funnel per clip:

```text
sampled -> SAM mask -> runtime area-valid -> unrefined coordinate-valid
-> proposal -> human visible -> accepted/corrected -> ambiguity-pass -> drawn
```

Before evaluation, each window independently requires at least:

- 20 `accepted` or `corrected` visible tips on runtime-area-valid,
  unrefined frames;
- no `pending` rows;
- a recorded disposition for every sampled frame.

Totals from Window A may not compensate for Window B. If a window lacks 20
eligible tips, choose a new non-overlapping window under a new campaign
version; do not tune the extractor after seeing bank results.

### Tests and commands

- [ ] Test full-frame coverage, default-pending behavior, clip-native-index joins,
      review state transitions and loopback/path containment, blind dependency
      audit, corrected coordinates, atomic resume, minima per clip, and lock
      tamper detection.
- [ ] Run:

```bash
uv run python -m pytest tests/test_label_barrel_gt.py \
  tests/test_barrel_tip.py -q
uv run python tools/label_barrel_gt.py propose \
  --config data/evaluation/t72_keypoint_real_v1/config.json
uv run python tools/label_barrel_gt.py review \
  --config data/evaluation/t72_keypoint_real_v1/config.json \
  --reviewer "$USER" --host 127.0.0.1 --port 7801
uv run python tools/label_barrel_gt.py finalize \
  --config data/evaluation/t72_keypoint_real_v1/config.json \
  --reviewer "$USER"
uv run python tools/label_barrel_gt.py verify \
  --inputs-lock data/annotations/gt/t72_keypoint_real_v1/inputs.lock.json
```

**Task 3 exit:** reviewed, bank-independent, hash-bound GT with at least 20
eligible visible tips in each window and no pending or silently omitted frame.

---

## Task 4: Run the paired offline baseline-versus-display-pose trial

### Files

- Create: `tools/eval_partpoints_real.py`
- Create: `tests/test_eval_partpoints_real.py`
- Produce: `footage/runs/t72_keypoint_real_v1/offline_rows.jsonl`
- Produce: `footage/runs/t72_keypoint_real_v1/offline_report.json`
- Produce: `footage/runs/t72_keypoint_real_v1/OFFLINE_REPORT.md`

### Evaluator isolation and candidate definition

The evaluator verifies `inputs.lock.json` before reading any input. It may use
production constants, query, geometry, and placement functions to reproduce
current behavior, but it consumes the frozen final match mask rather than
re-running refinement. It must implement candidate selection as a private
offline reference and must **not** import a future `display_pose()`
implementation; otherwise the code under consideration would define its own
expected result.

For each sampled frame, write a row carrying its GT disposition and shared
runtime funnel status. For each accepted/corrected visible GT frame that has a
raw mask, continue through the placement trial:

1. Load the frozen RGB, raw SAM mask, and final match mask by clip-native frame
   index and verify every hash.
2. Verify the recorded area decision and live environment against the lock;
   do not recompute a different campaign policy.
3. If the frozen final match mask has
   `match_coordinate_space == "upscaled_crop"`, record
   `refined_coordinate_space` and make the campaign
   inconclusive; do not grade crop coordinates as frame coordinates.
4. Query the full bank exactly once on the frozen final match mask and compare
   the result with the freeze-time identity snapshot.
5. Preserve `identity_score`, `identity_verdict`, `identity_pose`, and
   `identity_index` unchanged.
6. Record the per-frame verdict as evidence context and evaluate baseline
   placement with `identity_pose`; a `REJECT` is a low-evidence shape
   explanation, not a new identity claim.
7. Compute the fixed candidate:
   - if `identity_index` satisfies the locked first-hand T-72 predicate, reuse
     it;
   - otherwise score the same mask, restrict indices to
     rows satisfying that complete predicate, and take the deterministic
     lowest-index argmax;
   - if no first-hand row or score exists, candidate pose is `None`; never fall
     back to the identity pose in this trial.
8. Evaluate candidate placement on the same match mask and same GT.

Record candidate score, score margin to the next first-hand row, memory index,
`family`, `pose_confidence`, `alias_count`, and display pose as diagnostics.
No candidate score or margin threshold may be invented after results are seen.

### Exhaustive row schema

Write one row for every `frames.jsonl` row. `geometry_eligible` is true only for
accepted/corrected visible GT with a hash-valid raw mask inside the runtime area
gates and no unresolved refined coordinate space. `display_eligible` further
requires a non-null unchanged full-bank query; the per-frame verdict is a
diagnostic stratum, not an eligibility switch, because post-latch low evidence
does not revoke identity. Frame/mask/area/query failures remain in the full
funnel. Placement abstentions on a display-eligible row are failures in that
fixed denominator. Keep identity and display fields separate:

```text
clip_id, frame, clip_pts_s, source_pts_s, frame_sha256, mask_sha256,
match_mask_sha256, gt_status, gt_tip, geometry_eligible, display_eligible,
match_source, match_coordinate_space, refinement_reason,
target_long_side, area_status,
identity_score, identity_verdict, identity_index, identity_pose,
identity_pose_confidence,
baseline_status, baseline_gate, baseline_point, baseline_error_px,
baseline_error_canonical, baseline_error_normalized,
candidate_index, display_pose, display_pose_source, candidate_score,
candidate_margin, candidate_alias_count,
candidate_status, candidate_gate, candidate_point, candidate_error_px,
candidate_error_canonical, candidate_error_normalized
```

Statuses are exhaustive and mutually exclusive:

```text
drawn, frame_missing, mask_missing, area_floor, area_ceiling, query_none,
refined_coordinate_space, no_first_hand_pose,
annotation_missing,
missing_pose_key, orientation_ambiguous, missing_barrel_tip, internal_error
```

`display_pose` is never serialized as identity `pose`. If candidate selection
returns `None`, placement status is `no_first_hand_pose`; do not retain the baseline
pose by accident.

### Metrics

Use Task 2's independent `barrel_tip.canonical_geometry()` and
`barrel_tip.to_canonical()` on the raw SAM mask for GT and both predictions;
do not use production `hdc_det.partpoints` geometry to define the yardstick.
Record:

```python
error_px = euclidean(prediction_xy, gt_xy)
error_canonical = euclidean(
    to_canonical(prediction_xy, geometry),
    to_canonical(gt_xy, geometry),
)
error_normalized = error_px / target_long_side
```

For baseline and candidate, report overall and per-window. Here `eligible`
means `display_eligible`, fixed by GT, geometry, and the existence of the
unchanged identity query before either pose is placed:

- eligible GT count;
- drawn count and `coverage = drawn / eligible`;
- failure counts by status;
- median and p90 image-pixel error among drawn frames;
- median and p90 canonical error among drawn frames;
- median normalized error;
- `success@10px = count(error_px <= 10) / eligible` as a secondary metric;
- `success@3canon = count(error_canonical <= 3) / eligible` as the primary
  scale-normalized metric; every non-drawn eligible row is a failure.

Also report paired deltas on the fixed jointly-drawn cohort, the full-bank
winner's provenance split as a diagnostic only, and cross-tabs by clip and
target-size quartile. Do not interpret a raw known/estimated split as causal.

Frames are temporally autocorrelated. Form consecutive two-second blocks within
each clip and, on the jointly drawn rows, define per-frame improvement as
`baseline_error_canonical - candidate_error_canonical`. Resample blocks with
replacement separately per clip for 10,000 repetitions using seed 720819. For
each replicate, take the median improvement in each clip and average the two
clip medians with equal weight. The fifth percentile is the one-sided 95% lower
confidence bound used below. This does not turn two windows from one session
into independent-site evidence; state that limitation.

### Preregistered decision gate

Before inspecting results, encode these exact outcomes in the evaluator.

Preconditions for a valid decision:

- every lock/hash check passes;
- at least 20 display-eligible reviewed tips per window;
- at least 10 baseline drawn placements per window;
- at least 10 jointly drawn placements per window;
- at least 10 display-eligible estimated-top-1 frames overall and at least 3 in each
  window;
- no accepted/corrected frame uses unresolved refined-crop coordinates.
- neither method produces `internal_error`.

If a precondition fails, outcome is `inconclusive`.

With valid evidence, outcome is `proceed` only if all are true:

1. Candidate coverage is not lower by even one frame overall or in either
   window.
2. On jointly drawn frames, candidate median canonical error is lower in each
   window and at least 1.0 canonical pixel lower overall.
3. Candidate `success@3canon` over all eligible frames improves by at least
   0.05 overall and does not decrease in either window.
4. The temporal-block bootstrap one-sided 95% lower bound for paired
   canonical-error improvement is greater than zero.
5. Candidate overall jointly-drawn canonical p90 does not worsen; in either
   individual window it may worsen by at most 0.5 canonical pixel.

If evidence is valid but any criterion fails, outcome is `do_not_proceed`.
Only `proceed` authorizes Tasks 5 and 6. Never weaken the gate after reading the
result; a changed candidate or threshold requires a new locked campaign.

### Tests and command

- [ ] Test lock failure before bank load, clip-native-index joins, runtime area
      gates, refinement hard-stop, identity/display separation, deterministic
      first-hand-row argmax, candidate-None behavior, every status, canonical
      metric math, abstention denominators, per-window minima, block-bootstrap
      determinism, and all three outcomes.
- [ ] Run:

```bash
uv run python -m pytest tests/test_eval_partpoints_real.py -q
uv run python tools/eval_partpoints_real.py \
  --config data/evaluation/t72_keypoint_real_v1/config.json \
  --inputs-lock data/annotations/gt/t72_keypoint_real_v1/inputs.lock.json \
  --output footage/runs/t72_keypoint_real_v1
```

The tool always writes all three offline artifacts for `proceed`,
`do_not_proceed`, or `inconclusive`.

**Task 4 exit:** a paired, coverage-safe, scale-normalized offline decision.
If it is not `proceed`, skip Tasks 5 and 6 and execute Task 7's negative-result
path.

---

## Task 5: Implement the qualified display-pose selector, not yet wired

**Production conditional:** run only when Task 4 outcome is `proceed`.
**Demo:** execute through D1 without making an accuracy or release claim.

### Files

- Modify: `src/hdc_det/partpoints.py`
- Create: `tests/test_partpoints_display_pose.py`

### Runtime API

Add a display-only selector with an explicit result object:

```python
def select_display_pose(bank, mask, identity_pose, identity_index, annotation,
                        identity_score=None, strict=None) -> dict:
    """Return pose/provenance for annotation display; never a verdict."""

def place_explanation(mask, selection, annotation,
                      point_names=("barrel_tip",), gate=None) -> dict:
    """Return a status-preserving display record; never a verdict."""

def place_explanation_safe(mask, selection, annotation,
                           point_names=("barrel_tip",), gate=None) -> dict:
    """Failure-contained wrapper whose unexpected status is internal_error."""
```

The returned dictionary contains:

```text
pose|null, source, pose_confidence, memory_index|null,
score|null, margin|null, alias_count|null
```

Allowed sources are:

- `identity_first_hand`: indexed identity row satisfies the locked first-hand
  predicate; reuse it without
  a second score pass. Return the supplied identity score and a null margin.
- `best_first_hand`: identity row is estimated/unknown; deterministic argmax
  over rows satisfying the locked predicate on the same mask.
- `identity_fallback`: no auditable known-row metadata exists and permissive
  compatibility mode reuses the identity pose.
- `none`: strict mode refuses a fallback or no usable pose exists.

`HDC_PART_STRICT_POSE` controls only the last fallback. It does **not** mean
the unrestricted top-1 row must itself be known, and it does not collapse a
mixed bank to the fraction of render top-1 wins. Default remains permissive so
legacy metadata-free banks and the unchanged isolation fixture keep their
current display behavior. The shipped T-72 mixed bank has qualifying
first-hand rows, so its estimated identity winners use `best_first_hand` in
either mode.

Cache the qualifying first-hand index array with `weakref.WeakKeyDictionary`
(or on the bank instance), keyed within each bank by the annotation's locked
mesh/render-manifest identity; never cache by `id(bank)` or ignore the
sidecar's pose-key set. The cache must neither leak Bank instances nor return
stale rows after object collection. Candidate ties choose the lowest bank
index. Selection reads no verdict threshold and returns data only. Task 5
independently implements the exact locked predicate already
implemented by Task 4's offline reference, then proves equality on fixtures
and the locked corpus; it does not import candidate-selection code from the
offline tool. Neither implementation may substitute
`pose_confidence == "known"` alone or consult the known-bad `class_id` /
`variant` fields.

`place_explanation()` owns the reason mapping that current `place_safe()`
cannot express: selection with no pose becomes `no_first_hand_pose`; absent
sidecar pose key becomes `missing_pose_key`; ambiguity becomes
`orientation_ambiguous`; and a valid pose row without visible `barrel_tip`
becomes `missing_barrel_tip`. `placed` requires one finite in-frame
`barrel_tip`. The safe wrapper catches unexpected exceptions and returns
`internal_error` with no points. The pipeline-owned precondition
`refined_coordinates_unsupported` is created in Task 6 before placement is
called. Existing `place()` / `place_safe()` remain
compatible for callers and tests; the qualified runtime path uses the new
status-preserving API with `point_names=("barrel_tip",)`.

### Required tests

- [ ] First-hand identity row is reused without calling `score_vector()` again.
- [ ] Estimated real top-1 in a mixed bank selects the highest-scoring
      qualifying first-hand render row and matches Task 4's offline reference
      fixture exactly.
- [ ] Strict and permissive behavior differ only when no usable known metadata
      exists.
- [ ] A mixed bank with qualifying first-hand rows never falls through to an
      estimated pose in strict mode.
- [ ] `None` remains `None`; no baseline pose is accidentally retained.
- [ ] Score/margin/index/provenance are diagnostic and deterministic.
- [ ] Weak cache entries disappear after their bank is collected.
- [ ] Every placement failure maps to one explicit status, and qualified
      output never includes `barrel_mid` or `barrel_base`.
- [ ] A metadata-qualified row whose exact pose key is absent from the supplied
      annotation is excluded before argmax.
- [ ] Existing `tests/test_partpoints.py` stays green.

```bash
uv run python -m pytest tests/test_partpoints.py \
  tests/test_partpoints_display_pose.py -q
```

**Task 5 exit:** the unwired helper reproduces the preregistered candidate and
has safe cache/fallback semantics.

---

## Task 6: Wire honest runtime interpretability after the verdict is fixed

**Production conditional:** run only after Task 5 passes under Task 4's gate.
**Demo:** execute through D2 after D1's focused tests pass.

### Files

- Modify: `src/hdc_det/pipeline.py`
- Modify as needed: `src/hdc_det/trackio.py`
- Modify: `console/Drone Detection Console.dc.html`
- Create: `tests/test_pipeline_partpoints_display_pose.py`
- Modify: `tests/test_console_streaming_ui.py`
- Do **not** modify: `tests/test_partpoints_isolation.py`

### Pipeline order and data contract

In `record_from_output`, retain this order:

1. produce the SAM mask and apply area gates;
2. choose the exact match mask and query HDC;
3. fix `score`, `verdict`, identity `pose`, `memory_index`, match polygon,
   match source, and temporal inputs;
4. retain the unchanged per-frame verdict as evidence context; a `REJECT`
   remains eligible for a clearly labeled low-evidence shape explanation, but
   downgrade its serialized point to `identified: false`, name it
   `barrel_like_tip`, assign it to `SHAPE`, label it `BARREL-LIKE TIP`, and add
   `evidence: "low"` to `part_points`;
5. if the match mask is refined crop space, emit
   `refined_coordinates_unsupported` with no points;
6. only then select a display pose and call the status-preserving placement
   wrapper for `barrel_tip`;
7. never read `part_points` back into any decision path.

Keep `rec["pose"]` as the unrestricted identity pose. Store the display pose
only inside `rec["part_points"]`. For a non-refined T-72 match, emit:

```json
{
  "status": "placed",
  "identity_pose": [285.0, 75.0, 240.0],
  "display_pose": [300.0, 75.0, 240.0],
  "pose_source": "best_first_hand",
  "pose_confidence": "known",
  "display_memory_index": 123,
  "display_score": 0.81,
  "display_margin": 0.02,
  "alias_count": 1,
  "gate": 0.53,
  "threshold": 0.60,
  "blocked": false,
  "pose_key": "y300_p+075_r240.png",
  "points": [
    {"name": "barrel_tip", "part": "BARREL", "x": 811.2, "y": 402.7,
     "label": "BARREL TIP", "identified": true}
  ]
}
```

`status` is one of `placed`, `orientation_ambiguous`,
`no_first_hand_pose`, `missing_pose_key`,
`missing_barrel_tip`, `annotation_missing`,
`refined_coordinates_unsupported`, or `internal_error`.
Keep an empty `points` array and reason record when an explanation was
requested but withheld; this makes abstention visible to the operator. If part
points are disabled or no sidecar is loaded, the additive field may remain
absent for compatibility.

When `refined is True`, do not call frame-coordinate placement on the upscaled
crop mask. Emit `refined_coordinates_unsupported` with no points. A later task
may add an explicit refinement origin/scale inverse; this plan does not guess.

For `REJECT`, a placed point is a `LOW-EVIDENCE SHAPE EXPLANATION`, not a new
identity assertion. The console's existing temporal state remains authoritative
about whether the SAM track is confirmed or not. This boundary is serialized,
not UI-only: set `part_points.evidence` to `"low"`, every point's `identified`
to `false`, its name to `barrel_like_tip`, its part to `SHAPE`, and its label
to `BARREL-LIKE TIP`. Non-REJECT placed points retain the qualified
`barrel_tip` / `BARREL TIP` / `identified: true` annotation.

`trackio.serialize_frame()` and the server's existing forward-safe
`part_points` projection must preserve the additive structure without exposing
it as a decision input.

### Operator-facing behavior

The console continues drawing dots only when the SAM-mask layer is enabled.
Add a compact provenance label:

- `FIRST-HAND POSE` for `identity_first_hand` or `best_first_hand`;
- `FALLBACK POSE` for compatibility fallback;
- `LOW-EVIDENCE SHAPE EXPLANATION` when the current per-frame verdict is
  `REJECT`;
- an explicit withheld reason for orientation ambiguity, unavailable
  first-hand pose, missing annotation, or refined coordinate space.

The normal HDC orientation card continues showing identity `pose`; do not
silently replace it with display pose. The point overlay/card may show the
separate display pose and source. No UI action or display metric writes back
to the run, verdict, or temporal decision.

### Required tests

- [ ] Add a mixed-bank integration fixture where an estimated real row wins
      identity and a different known render row wins display. Assert identity
      score, verdict, pose, and memory index remain the unrestricted values;
      only `part_points.display_pose` differs.
- [ ] Add a refined-mask fixture and assert no full-frame point is serialized,
      with status `refined_coordinates_unsupported`.
- [ ] Test identity-first-hand reuse, candidate-None abstention, missing pose key,
      invisible barrel tip, and ambiguity block serialization.
- [ ] Test that `REJECT` may retain a point, leaves temporal/identity fields
      untouched, serializes `evidence: "low"`, `identified: false`,
      `barrel_like_tip`, `SHAPE`, and `BARREL-LIKE TIP`, and is labeled
      low-evidence in the console.
- [ ] Test console provenance/withheld labels and that existing HDC orientation
      still uses segment identity `pose`.
- [ ] Run the unchanged isolation test and prove its overlay engages.
- [ ] Run focused and full suites:

```bash
uv run python -m pytest \
  tests/test_partpoints.py \
  tests/test_partpoints_display_pose.py \
  tests/test_pipeline_partpoints_display_pose.py \
  tests/test_partpoints_isolation.py \
  tests/test_console_streaming_ui.py -q
uv run python -m pytest
uv run python scripts/pack_runtime.py
```

### Runtime cost gate

On the locked accepted masks, report selector latency separately for
`identity_first_hand` reuse and `best_first_hand` rescoring. On the founder-live
target machine, the added selector's p95 must be no more than 25 ms per
eligible frame. If it exceeds that, do not ship this synchronous wiring;
report the result and design a separately reviewed cache/shared-score
optimization that still preserves identity isolation.

**Task 6 exit:** runtime emits provenance-aware, honest barrel explanations;
identity output is bit-identical; refined coordinates are suppressed; focused
tests, full suite, packer, and latency gate pass.

---

## Task 7: Verify implementation parity and publish the truthful outcome

### Files

- Produce: `footage/runs/t72_keypoint_real_v1/runtime_parity.json`
- Produce: `footage/runs/t72_keypoint_real_v1/report.json`
- Produce: `footage/runs/t72_keypoint_real_v1/REPORT.md`
- Modify on successful runtime promotion only: `AGENTS.md`, `CLAUDE.md`, and
  the relevant runtime-env documentation

### Proceed path

- [ ] Re-run the locked evaluator in runtime-helper parity mode without
      re-propagating SAM:

```bash
uv run python tools/eval_partpoints_real.py \
  --config data/evaluation/t72_keypoint_real_v1/config.json \
  --inputs-lock data/annotations/gt/t72_keypoint_real_v1/inputs.lock.json \
  --output footage/runs/t72_keypoint_real_v1 \
  --runtime-parity
```

- [ ] Require exact per-frame equality between the offline candidate and
      production helper for display index/source/status and the values that
      cross the runtime serialization boundary: score rounded to four decimals,
      pose rounded to one decimal, gate rounded to four decimals, and point
      coordinates rounded to one decimal. Raw pre-serialization floats are
      compared with `abs <= 1e-7`, not byte equality across BLAS kernels.
- [ ] Require the serialized identity score, verdict, pose, and memory index to
      match the offline baseline under the same rounding contract.
- [ ] Require all Task 4 release metrics still pass, the full suite remains
      green, and the latency gate passes.
- [ ] Run one console smoke test on each locked window. Confirm dots follow the
      mask toggle, identity and display pose are labeled separately, and
      withheld reasons are visible.

Any mismatch produces final outcome `implementation_mismatch`; do not retain
the runtime wiring or document the feature as shipped.

Tasks 5 and 6 remain unmerged work in the isolated feature worktree until this
gate returns final `proceed`. A negative outcome simply leaves that worktree
unpromoted; do not reset, clean, or overwrite the owner's source tree.

### Negative-result path

If Task 4 is `do_not_proceed` or `inconclusive`, or Tasks 5/6 fail, skip or
remove the unqualified runtime wiring. Preserve the benchmark artifacts and
write the negative outcome. Do not claim best-known display pose is live.

### Final report contract

Always write `report.json` and `REPORT.md` with:

- outcome: `proceed`, `do_not_proceed`, `inconclusive`, or
  `implementation_mismatch`;
- all input/lock/tool/Git hashes;
- the complete per-window frame funnel;
- baseline and candidate coverage, failures, image/canonical/normalized error,
  paired deltas, bootstrap bound, tail behavior, and latency;
- diagnostic provenance/size splits;
- exact decision-gate checks with pass/fail values;
- single-session and visible-2D-muzzle limitations;
- whether runtime code and docs were retained.

Never hard-code an expected percentage or copy a stale number into docs.
Derive every figure from `offline_report.json`/`runtime_parity.json`.

Only a final `proceed` may update both `AGENTS.md` and `CLAUDE.md` with the new
display-pose invariant and document `HDC_PART_STRICT_POSE`. The invariant must
say explicitly that identity `pose` remains unrestricted, display pose is
separate and first-hand when available, refined masks withhold points, and no
point field can affect a verdict. Negative outcomes update only the campaign
report unless a general caution discovered by the benchmark belongs in the
authoritative docs.

**Task 7 exit:** locked artifacts and one truthful final outcome. A successful
outcome provides runtime T-72 barrel interpretability with visible provenance
and unchanged detection decisions; every other outcome leaves runtime
behavior unclaimed.

---

## Final definition of done

The work is complete only when all applicable statements are true:

- The prerequisite baseline is clean, tracked, and test-green.
- The T-72 corpus is dedicated, immutable, complete, and hash-verified; the
  shared Shahed corpus is untouched.
- Every GT frame was blindly reviewed by native index; no pending or silently
  omitted frame remains.
- The offline result used paired fixed-frame metrics, canonical error,
  coverage-safe denominators, per-window minima, temporal-block uncertainty,
  and the preregistered gate.
- Runtime integration occurred only after `proceed`.
- Identity fields and temporal decisions are bit-identical with and without
  interpretability; `tests/test_partpoints_isolation.py` passed unchanged.
- Refined crop-space masks never emit fake full-frame points.
- The operator can see the barrel overlay's display-pose provenance or the
  reason it was withheld while the HDC identity pose remains separately
  visible.
- `REPORT.md` states the actual outcome and limitations, and successful
  runtime behavior is documented consistently in both authoritative agent
  docs.
