# AGENTS.md

This file provides guidance to Codex when working with this repository.

## Current Runtime

The live application's identity path is **SAM2 video predictor + HDC bank**,
fronted by acquisition-only seeding:

`video frames -> ONE seed box -> SAM2 propagates the mask -> HDC silhouette matching per frame`

The operator may supply the box for either preset. In drone auto mode,
`hdc_det/seedbox.py` uses camera-motion-compensated residual motion (LK flow +
RANSAC homography warp, then 3-frame diff) to nominate up to three boxes.
`hdc_det/autoselect.py` evaluates those proposals through the real SAM2/HDC
path and selects the track with the strongest sustained 4-of-7 HDC evidence.
Motion nominates boxes; it never labels a target.

Tank auto mode is an explicit demo-only exception to the classical auto-seed
rule. `hdc_det/semantic_seed.py` runs the pinned OWLv2 checkpoint on frame zero,
applies a provisional confidence gate (default 0.50), and passes the top box to
SAM2. It may abstain, and the model is released before propagation. The OWLv2
label and confidence are acquisition provenance only: they never enter the HDC
query, per-frame verdict, or confirmation latch. A manual tank box bypasses
OWLv2 completely. Do not describe this convenience as a qualified detector.

SAM2 segments and the selected HDC bank remains the only identity
decision-maker (MATCH_STRICT / MATCH_LOOSE / REJECT).
The live identity state is temporal: `video_goal.tracked_identity_decision`
requires the locked rule's `min_hits` as consecutive HDC matches, then latches
that identity to SAM2 object id 1. Later low HDC rechecks remain visible as
diagnostics but cannot revoke the identity while that SAM track has a valid
mask. A missing mask is `TRACK LOST`; the same SAM object id resumes the
latched identity if propagation recovers. This latch is not another identity
model, and the held-out clip qualification decision remains separately
available under `run.decision.confirmed`.

There is no crop-zoom super-resolution, point-match verifier, object tracker
outside SAM2, YOLO path, or SAM1 endpoint. The current barrel-tip marker is a
post-verdict projection for display; it is not a live-image point matcher.

Drone auto-seed evidence and limits: the original motion-only run is
`footage/runs/motion_seed_ablation/REPORT.md` (rank 1 passed 2/3). The top-K
completion is `footage/runs/auto_seed_topk_real3/REPORT.md`: motion rank 1
selected the target on 1/3 real clips while SAM/HDC top-K selected it on 3/3.
That run propagated candidates to clip end, so it validates selection quality,
not low latency; add negatives and validate a short preview before claiming a
general detector. The tank OWLv2 seed gate has not passed an equivalent
qualification and must remain labeled demo-only.

## Layout (src package since 2026-07-09)

- `src/hdc_det/` — the runtime package (installed editable by `uv sync`); all
  intra-repo imports are `from hdc_det.<mod> import ...`.
- `scripts/` — CLIs: `track_video.py` (leaned video path), `pack_runtime.py`,
  `vp_probe.py` (offline seeded segmentation diagnostic, not a runtime
  reference implementation).
- `tools/` — offline: `build_bank.py`, `harvest_silhouettes.py`,
  `extract_ortho.py`, `calibrate.py`, `render_sweep.py`, `verify_rff.py`,
  `dataset.py`.
- `data/` — local binary banks and render/harvest inputs plus their small
  manifests, rules, and source ledgers. Binary payloads are gitignored; path
  resolution lives in `hdc_det/paths.py` (`HDC_DET_ROOT` override).
- `assets/` — slides, writeup, diagrams, screenshots, and compact validation
  evidence. Rebuildable demo-scene pixels are not versioned.
- `footage/` — `clips/{real,synthetic,source}/` + `runs/` (grouped by campaign);
  see `footage/README.md`.

Important files:

- `src/hdc_det/pipeline.py` — the leaned pipeline: `build_video_predictor()` +
  `segment_and_match(frames, seed_box, bank, predictor, ...)` (seed once,
  propagate, `bank.query` per mask). This is the runtime. `scripts/vp_probe.py`
  is an offline segmentation probe only.
- `src/hdc_det/server.py` — FastAPI backend at `http://127.0.0.1:7799`; `/api/state` and `/api/video/jobs` (a job = uploaded video + `seed_box`).
- `src/hdc_det/semantic_seed.py` — lazy, pinned OWLv2 tank box proposer used
  only by demo auto-seeding; it does not identify the propagated track.
- `console/Drone Detection Console.dc.html` — browser UI; video jobs (with a seed-box input) + memory-bank view.
- `src/hdc_det/hdc.py`, `data/bank.npz` — silhouette normalization, RFF encoder, and Shahed-136 memory bank.
- `src/hdc_det/annotate.py` / `trackio.py` — per-frame overlay render + serialize
  (single-record `{index, segments:[{bbox,score,verdict,pose,polygon,
  match_polygon,match_source}]}`). `polygon` is the SAM tracking contour;
  `match_polygon` is the exact silhouette handed to HDC.
- `src/hdc_det/mask_geometry.py` — mask-to-bbox and mask-to-polygon conversion;
  this keeps geometry out of the pure output serializer.
- `src/hdc_det/evalcore.py` — `MIN_AREA`/`MAX_FRAC` area gate (floor + blown-mask ceiling); `framesource.py` — frame sampling; `runtime_device.py` — device pick.
- `src/hdc_det/partpoints.py` — display-only mesh-annotation projection. It
  does not detect a point from current-frame pixels and does not lock points.

## Commands

```bash
uv run python -m hdc_det.server
uv run python scripts/track_video.py --video footage/clips/real/shahed_136.mp4 --seed-frame 6 --seed-box 275 390 350 445 --fps 6 --max-long-side 1024
uv run python -m pytest
uv run python scripts/pack_runtime.py   # build HDC_Det_runtime_<date>.zip (runtime-only distro)
```

Never hand-roll the runtime zip: `scripts/pack_runtime.py` computes the
python file set from the import graph.

SAM2 loading is `pipeline.build_video_predictor()` via
`SAM2VideoPredictor.from_pretrained(HDC_SAM2_HF_MODEL)`
(default: `facebook/sam2.1-hiera-tiny`).

Runtime env flags: `HDC_SAM2_HF_MODEL` picks the SAM2 checkpoint;
`HDC_STRICT` / `HDC_LOOSE` override the bank
verdict thresholds (defaults 0.70 / 0.50 — loose assumes the clean-scene
seeded regime; raise to 0.60 for cluttered/full-frame segmentation);
`HDC_REFINE_MAX_PX` (default 16, 0 = off) gates the tiny-target silhouette
refinement and `HDC_REFINE_LOOSE` (default 0.60) is the loose floor applied
to refined masks (see `hdc_det/refine.py`). `HDC_DET_TANK_SEED_THRESHOLD`
overrides the provisional OWLv2 tank seed gate for experiments; changing it
does not qualify the seeder.

## Design Invariants

- The identity path is exactly two stages: SAM2 (video predictor) segments,
  then the selected HDC bank identifies. Seed proposals may choose where SAM2
  starts, but no proposal label or score can decide identity.
- SAM2 is a promptable mask extractor, not the detector. It is seeded by ONE
  box and propagates via its own streaming memory.
- The drone motion proposer (`seedbox.py`) is a SEEDING stage, not a detection
  stage:
  it may only nominate boxes, must stay classical CV, emit full-extent boxes,
  and never label anything. Its algorithm and parameters remain frozen to the
  ablation-validated camcomp proposer
  (`footage/runs/motion_seed_ablation/proposers/camcomp/`). The runtime top-K
  ordering in `autoselect.py` is separately frozen to the three-real-clip
  ablation (`footage/runs/auto_seed_topk_real3/`): sustained 4-of-7 support,
  then STRICT rate, safe-hit rate, p90, median, coverage, motion confidence.
  Change either only with a new ground-truth ablation.
- The tank OWLv2 proposer is a narrowly scoped, optional demo seeder. It runs
  only for an unseeded tank job, may abstain, and cannot feed its class label or
  confidence into HDC or confirmation. Treat changes to its model, queries, or
  gate as acquisition experiments, not identity improvements.
- HDC bank matching makes the shape decision from normalized silhouettes.
- Runtime confirmation is one-way for a continuing SAM object id: consecutive
  HDC evidence may promote TRACKING -> CONFIRMED, but subsequent score noise
  cannot demote it. Only loss/change of the SAM track removes confirmation
  from the current frame; raw per-frame HDC verdicts are never rewritten.
- Matching remains shape-only: no color, texture, or background features in the bank.
- Tiny-target refinement (`hdc_det/refine.py`, added 2026-07-17) is silhouette
  CONDITIONING, not a detection stage: when SAM's mask is under
  `HDC_REFINE_MAX_PX` (16) long-side, an Otsu threshold inside SAM's own box
  replaces the silhouette handed to `bank.query` — guarded by contrast >= 25,
  IoU >= 0.30 vs the SAM mask, and area ratio 0.3-3.0x, falling back to the SAM
  mask otherwise. The SAM mask stays the tracked object and owns `bbox` and
  `polygon`; the separately serialized `match_polygon` records the exact
  refined-or-fallback silhouette scored by HDC. Refined masks are verdict-ed
  with the stricter `HDC_REFINE_LOOSE` (0.60) floor. This is NOT crop-zoom SR
  before SAM (still banned): nothing is upscaled on the way into SAM2, and no
  new stage makes detection decisions.
- The current barrel-tip overlay is a demo-only, unqualified projection from a
  baked 3D annotation and selected bank-memory pose into the live mask's
  geometry. It runs only after the HDC fields are final. It does not inspect
  current-frame RGB evidence to locate the physical barrel tip, does not prove
  visibility, and does not acquire or lock a point over time. It must fail
  closed and remain visually labeled as a projected annotation. The next
  point-matching sprint is specified separately in
  `docs/NEXT_SPRINT_POINT_LOCK.md`; its output must remain independent of HDC.
- Keep the bank encoder constants in `hdc.py` stable unless rebuilding `bank.npz`.
- The console's HDC Shape Match panel is display-only: it visualizes the
  strongest valid `match_polygon` from the trailing seven frames and its bank
  comparison. Any browser-side shape diagnostics are explanatory only and
  cannot affect a verdict.
- Do NOT reintroduce crop-zoom SR, point-match as a decision input,
  object/identity tracking outside SAM2, YOLO, SAM1,
  or `/api/detect` / `/api/track/*` paths, and do NOT put motion back INSIDE
  the detection path (mask/verdict decisions). Rebuild the bank with
  `tools/build_bank.py`; harvest new silhouettes with
  `harvest_silhouettes.py` / `extract_ortho.py`.
- The shipped `data/bank.npz` (2026-07-16, 1,968 memories) is built with
  `--render-dedupe-threshold 0.9737` (canonical cosine ≡ public score 0.90):
  render/render_aug near-duplicates are pruned to manifest aliases; real
  memories are never pruned. Reproduce with
  `uv run python tools/build_bank.py --reals data/bank_sources/harvest/vid136
  data/bank_sources/harvest/photos data/bank_sources/harvest/ortho335
  data/bank_sources/harvest/photos2 --render-dedupe-threshold 0.9737`.
  Compare a rebuilt bank against the frozen eval corpus before promoting it;
  local reference artifacts include `data/bank_prededupe.npz` and
  `footage/eval_corpus/eval_bank_prededupe.json`.

## Repository Hygiene

Follow `docs/ARTIFACT_POLICY.md`. In particular, do not stage generated banks,
render pixels, source video, frame sequences, overlays, or job payloads.
`northstar-vision` and the local `main` branch currently have unrelated Git
histories; do not reset, rebase, or merge to make status look clean. Preserve
the current tree, stage exact reviewed paths, and obtain explicit permission
before committing.
