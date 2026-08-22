# HDC_Det — Full Project Scan (decision-support)

> **Historical snapshot (2026-06-20).** This describes the removed SAM1,
> motion/temporal, and early console paths. It is retained for provenance, not
> as runtime documentation. See `AGENTS.md` and `docs/README_RUNTIME.md` for
> the current system.

**Date:** 2026-06-20 · **Branch:** `northstar-vision` · **HEAD:** `8f24caa`
**Method:** 6 parallel read-only agents, one per subsystem, synthesized here. Read-only — no code changed.
**Purpose:** a single reference for making the live-video-demo decision (and others). Sections 1–6 are the per-subsystem detail; the top matter is the synthesis.

---

## Executive summary

The project is a **shape-only drone detector**: SAM segments a frame → each silhouette is scale-normalized to 64×64 → RFF-encoded → cosine-matched against a 3,744-view Shahed-136 render bank, with two thresholds (**strict 0.78 / loose 0.48**) grading every score. Three subsystems are built and self-consistent:

- **Spatial** (per-frame SAM→HDC): `detect.py`, `app.py`, `hdc.py`, `bank.npz`. Mature, verified.
- **Temporal** (tracking): `motion.py` + `temporal.py` VSA `TrackManager`, tentative→confirmed lifecycle. Prototype, verified **in isolation** on synthetic tracks.
- **Web console + backend** (`server.py` + `console/Drone Detection Console.dc.html`): the live-demo path. Already has **working video upload**, a 4-stage pipeline view, an A/B "SAM vs filled-box" explainer, and a fully-offline STANDBY mode.

**Three facts dominate every near-term decision:**

1. **Everything is synthetic.** Bank, demo scenes, validation data, and temporal video are all render-derived. The validation gate explicitly validates *mechanics, not the synthetic→real gap* ("high target scores partly just confirm the renderer matches itself"). No real footage has run through the pipeline yet. The user owns **Det-Fly** (real air-to-air sky data) as the gating real-data drop — but its drones aren't Shahed, so it's a **negative/control**, not positive hero footage.

2. **The live demo's bottleneck is structural.** The console runs **full-frame SAM (`points_per_side=32`, ViT-B/MPS) per posted frame, serially** — `console/make_explain.py` documents **~7.5 s/frame**. The uploader caps at **40 frames @ 3 fps**, so a clip ≥~13 s takes **~5 minutes** wall-clock. It is functional but **not interactive**. (Details + honest lever analysis below.)

3. **Stage 3 (structural alignment) does not exist** as the writeup describes (no 3D wings/nose/tail pose-lock). The console's silhouette-vs-canonical A/B overlay is an *interpretability surrogate* — do not demo it as "structural confirmation."

**Safe demo today:** the console's **STANDBY mode** is fully real (8 verified scenes, real renders, real precomputed scores, a real track-replay log) and **instant**. LIVE upload is impressive but fragile under time pressure.

**Done-but-uncommitted:** a clean `detect.pick_device()` device-routing refactor (CUDA→MPS→CPU, all entry points re-pointed) — safe to commit independently of the in-flight console explainability work.

---

## Throughput reality (the crux of the live-demo decision)

Per-frame SAM cost splits into two parts that behave very differently:

- **Image encode (ViT-B):** SAM resizes the longest side to **1024 px internally** and runs the ViT **once per frame**. This is a **fixed floor** — paid in full even on empty sky, and **not reduced** by feeding a smaller frame (it gets upscaled to 1024) **nor by cropping to an ROI** (a crop is also resized to 1024 and re-encoded — multiple ROIs cost *more*, not less).
- **Mask decode + NMS:** a `points_per_side²` = **1,024-point** prompt grid + dedup. This part **scales with `points_per_side²`** and is the only cheaply-reducible piece.

**Consequences for the levers people reach for:**

| Lever | Effect | Honest caveat |
|---|---|---|
| `points_per_side` 32→16 | ~4× less *decode/NMS*; **zero** effect on the fixed encode | **Directly drops small-target recall** — wider grid spacing misses ~10–15 px drones (the far/small axis the advisor cares about). Re-validate via `validate.py`. |
| Lower input resolution | ≈ **no-op** | SAM resizes to 1024 internally regardless. |
| ROI-crop SAM per frame | Does **not** lower the encode floor | Each crop re-encodes at 1024; >1 ROI is *worse*. Only helps if it means *restricting the point grid* (≈ same as lowering points) — not re-encoding crops. |
| **Frame-skip / discovery beats** | **Real win** — run SAM every N frames, coast on the cheap motion tracker between | Bounded new-target latency (≤N frames). **Promotion still needs SAM evidence** (motion/REJECT never promote), so beats must recur. Hooks exist (`tm.rois()`, motion-stage detections) — only the scheduling glue is unimplemented. |
| **Faster backbone** (MobileSAM/FastSAM) | **Real win** on the fixed encode | Model swap; must re-verify match quality through the gate. Not "cheap." |
| Precompute offline → play back | Removes live cost entirely | Not "live upload"; but STANDBY already proves this works. |

**Bottom line:** the only things that actually make a clip *feel live* are **discovery-beats/frame-skip** and/or a **faster backbone**. The cheap SAM knobs don't touch the encode floor and fight the small-target story. This is the central trade to decide.

---

## Cross-cutting risks & gaps

- **`SEED` + `normalize_mask` coupling is the #1 silent-failure risk.** Changing either, or rebuilding the bank with altered normalization, requires regenerating `bank.npz` *and* re-running calibration/validation — mismatches produce plausible-but-wrong scores **with no exception**.
- **Loose-band false positives are by-design.** Triangle/deltoid/kite/bird shapes intentionally land loose ("track & re-query"). Over real sky this *will* fire; the demo narrative must frame it that way, not hide it.
- **Featureless-sky junk segments.** Lenient SAM hallucinates segments in flat sky → loose-band FPs. The demo-scene generator counters this with per-scene texture knobs; any new flat-sky clip reintroduces it.
- **Server SAM thresholds (0.86/0.9) are hardcoded**, not request-tunable, and diverge from `detect.py`'s documented lenient defaults — can't loosen for fog live without editing `server.py:50`.
- **Console robustness:** one fetch error aborts the whole video run (no retry/resume); `SESSIONS` never evict; single shared SAM/tracker (no concurrency safety).
- **No real sensor noise / motion / video-degradation generator.** `make_demo_scenes.py` does fog/blur/contrast/scale on **stills only**; `synth_video.py` makes clips but with **no degradation knobs**. "Fog/noise/far *video* clips" needs new code in either module.
- **Multi-airframe unbuilt** — bank is Shahed-only; no ambiguity/margin state.

## The honest claim (for an advisor demo)

Defensible: *"shape-based silhouette matching stays useful where appearance-based detectors struggle — **as long as segmentation still recovers the silhouette.**"* Scale-normalization genuinely removes distance, but **only down to the segmentation floor (~25–35 px safe; 10–15 px is the boundary, shown as a boundary).** Pixel noise is irrelevant post-segmentation; shape-destroying blur/heavy-fog/thermal-blob is where it breaks. YOLO side-by-side is a **strawman** (no Shahed class); the honest contrast is the **SAM-silhouette vs filled-box A/B already wired into `server.py`**, which isolates the value of the silhouette itself.

---

## Locked decisions (invariants)

**LD-1 — SAM is the sole input to the HDC bank (locked 2026-06-20).**
Only SAM-quality silhouettes are ever queried against the bank, run through the full `normalize_mask → RFF encode → cosine` chain. Motion ROIs / bounding boxes / frame-difference masks are **never** queried against the bank — they contribute *location and timing only*. Rationale: (1) any motion-derived shape is a strictly lower-fidelity copy of the same silhouette SAM produces (a filled box scores below the silhouette per the A/B; a frame-diff mask is edge-ghosted and hollow); (2) the bank and the 0.78/0.48 thresholds are calibrated on SAM/render-alpha-quality silhouettes, so any other input is off-distribution and the calibrated thresholds do not apply. **Throughput consequence:** the quality-safe speed lever is skipping *when* SAM runs (discovery beats), never degrading *what* it segments (ROI cropping that could clip the silhouette). Current code already honors LD-1 — motion detections carry no score/verdict/pose and never reach `Bank.query`.

### Architecture is a loop, not a chain (motion/tracking's dual role)

SAM sits in the middle of a cycle. Motion + tracking appear in **two places at once**:

```
   ┌──────────────────── feedback (next-frame predictions) ──────────────────┐
   │                                                                          │
   ▼                                                                          │
ATTENTION                  SAM                   HDC BANK                 TRACKER
(where/when) ──────▶  segment pixels  ──────▶  match silhouette ──────▶  fuse over time
 • motion ROIs        (SAM-only input,          (LD-1: SAM-only)         • confirm identity
 • track predictions   full frame or             score/verdict/pose       • predict next loc
                       within ROI)                                        • emit novel ROIs
```

1. **Upstream of SAM — attention prior.** In the optimized (not-yet-wired) design, motion ROIs *and the tracker's constant-velocity predictions* tell SAM **where and when** to run. The tracker is the stronger source: it predicts where a known drone will be even on a frame where it briefly stops moving and motion goes quiet.
2. **Downstream of SAM — temporal consumer.** The tracker *consumes* SAM's identity verdicts to confirm tracks and maintain continuity. This is its primary job and happens *after* SAM/HDC.

**Two guardrails (corollaries of LD-1):**
- Motion/tracking scopes **where/when** SAM looks — never **what** SAM segments. SAM always operates on real pixels; the proposers only point it.
- Neither motion nor the tracker ever feeds the **bank**. They steer SAM; SAM alone feeds the bank.

One-liner: *motion + tracking are an attention prior that steers SAM (where/when) and simultaneously the temporal consumer of SAM's output (confirm/continue) — never a content source for SAM, never an input to the bank.*

---

# Per-subsystem detail

*(Sections below are the verbatim findings of the six scan agents.)*

## 1. Matching Engine Core (HDC/RFF + bank)

### Files
- `hdc.py` — canonical matching engine: `normalize_mask`, `RFFEncoder`, `Bank`. The single source of truth for the normalize→encode→score contract; imported by both training and runtime.
- `build_bank.py` — encodes every render's alpha-channel silhouette into the fine-grained production bank `bank.npz` and runs a self-retrieval check.
- `calibrate.py` — exact-kernel γ sweep + bank-granularity comparison; produces `calibration/` (cached features, plots). Justifies γ, granularity, thresholds.
- `verify_rff.py` — confirms the finite-D RFF encoder reproduces the exact-kernel similarities/AUC/threshold verdicts that calibration assumed.
- `render_sweep.py` — Blender headless generator: renders the airframe over a yaw/pitch/roll grid; PNG alpha channel = pixel-perfect silhouette mask (no segmentation of renders).
- `renders/manifest.csv` — maps each render filename → exact pose (yaw/pitch/roll degrees).
- `bank.npz` — production bank artifact (3744 × 10240 fp16 memories + poses + encoder spec).
- `calibration/` — `features.npz` cache + 4 diagnostic PNGs.

### Key components

**`normalize_mask(mask)` — `hdc.py:25-42`** (train/inference-shared). Steps:
1. Coerce to bool; if empty → `None` (`hdc.py:28-31`).
2. Tight bbox crop to the mask's nonzero extent (`hdc.py:32`).
3. Aspect-preserving resize: `s = CANON/max(h,w)`, BILINEAR, so the longer side becomes 64 px (`hdc.py:34-37`). **This is where scale/distance is removed.**
4. Center-paste onto a 64×64 black canvas (`hdc.py:38-39`).
5. Re-binarize at >127, flatten to length-4096 float32 (`hdc.py:40`).
6. L2-normalize; return unit vector (or `None` if zero norm) (`hdc.py:41-42`).

**`RFFEncoder` — `hdc.py:45-61`.** Random Fourier features approximating the Gaussian kernel `k(x,y)=exp(-γ‖x−y‖²)` (OnlineHD scheme).
- `__init__(dim=10240, gamma=2.0, input_dim=4096, seed=7)`: `W ~ N(0, √(2γ))` shape `(dim, input_dim)`, `phi ~ U[0,2π)` length `dim`, both seeded by `SEED` (`hdc.py:51-54`).
- `encode(X)` → `(n, dim)` unit-norm hypervectors: `H = cos(X·Wᵀ + phi)`, then row L2-normalize (`hdc.py:57-61`). After unit-norm, dot product = cosine ≈ exact kernel value.

**`Bank` — `hdc.py:64-114`.** One hypervector per view (no bundling).
- `_score_and_index(mask)` (`hdc.py:72-80`): single definition of raw score + argmax. Returns `(best_score, best_index)` or `None`. Cost per query = one normalize + one encode (4096×10240 matmul) + one `M @ v` (3744×10240 matmul).
- `score(mask)` → raw best similarity float, no thresholds (`hdc.py:82-85`).
- `query(mask)` → **return contract** `(score, verdict, best_pose)` or `None` for empty mask (`hdc.py:87-100`). Verdict: `score≥0.78` → `"MATCH_STRICT"`; `≥0.48` → `"MATCH_LOOSE"`; else `"REJECT"`. `best_pose` is `tuple(poses[argmax])` = (yaw,pitch,roll).
- `save` (`hdc.py:102-107`): writes `M` as **fp16**, plus poses and the full encoder spec (dim/gamma/seed/canon/strict/loose). `load` (`hdc.py:109-114`) reconstructs the encoder from the stored spec, so a loaded bank's queries are guaranteed to use the same projection.

**`build_bank.py` flow — `build_bank.py:22-61`.**
1. Read `manifest.csv`; for each row open the PNG, take alpha>127 as the mask, `normalize_mask` it (`build_bank.py:23-36`).
2. Stack features, `enc.encode(...)` all at once, wrap in `Bank`, save to `bank.npz` (`build_bank.py:40-44`).
3. **Self-retrieval check** (`build_bank.py:51-61`): `M@Mᵀ`, mask diagonal, find each row's nearest neighbor. A tie (`sim≥1−1e-4`) is acceptable **only** if the two input masks are also near-identical (`input_cos≥0.9999`) — i.e. a genuine pose-equivalent duplicate. Any tie between non-duplicate views = FAIL.

### Invariants & calibrated constants (`hdc.py:17-22`)
- `CANON = 64`, `GAMMA = 2.0`, `DIM = 10_240`, `SEED = 7`, `STRICT = 0.78`, `LOOSE = 0.48`, L2-normalized input.
- **`SEED` must never change after a bank is built** — `W`/`phi` are regenerated from it at load; a different seed = a different projection, making stored `M` and fresh query vectors live in incompatible spaces (silent garbage scores, not an error). The bank stores `seed` so `load` reproduces it exactly.
- **`normalize_mask` must stay bit-identical on both paths.** Training (`build_bank.py`) and runtime both call the same `hdc.normalize_mask`. Any divergence (resize filter, threshold, centering, crop) shifts the query off the manifold the bank was built on. (Note: `calibrate.py:37-53` keeps a near-duplicate copy of `normalize_mask` for the offline study — same logic; the production path uses only `hdc.py`'s.)
- **γ = 2.0 / D = 10240 / 64×64 / fine bank** are empirically chosen, not arbitrary: `calibrate.py` shows fine-bank AUC ≈ 0.98 vs ≈ 0.58 for 90° bundles; γ=2 maximizes degraded-true-vs-distractor separation. Changing any of these invalidates the calibrated thresholds.
- L2-normalization is what makes `dot = cosine ≈ exp(-γ‖x−y‖²)`; without it the kernel approximation and thresholds are meaningless.

### Data
- `bank.npz`: `M` (3744, 10240) **float16**; `poses` (3744, 3) float64; scalars `dim=10240, gamma=2.0, seed=7, canon=64, strict=0.78, loose=0.48`. On-disk ~67 MB. `M` is fp16 on disk but `load` upcasts to float32 (`hdc.py:114`).
- `renders/`: **3744 RGBA PNGs** + `manifest.csv` (3744 data rows). Pose grid in the bank: **24 yaw × 13 pitch × 12 roll = 3744** (yaw 0–345 step 15; pitch −90…+90 step 15 → 13 incl. both poles; roll 0–330 step 30).
- `manifest.csv` schema: `filename, yaw_deg, pitch_deg, roll_deg`; filename pattern `y{yaw:03d}_p{pitch:+04d}_r{roll:03d}.png`.
- **Duplicate-pose caveat**: ~1,188 views have pose-equivalent duplicates (Euler degeneracy at ±90° pitch poles + bilateral airframe symmetry → bit-identical silhouettes). The self-check tolerates these; detection is unaffected but **pose readout is ambiguous up to the silhouette symmetry group**. Stage 3 (not built) would disambiguate.

### Current state
- Artifacts present and consistent: `bank.npz` (67 MB, 3744×10240 fp16), all 3744 renders + manifest, `calibration/features.npz` + 4 plots.
- Self-verifying by design: `build_bank.py` prints PASS/FAIL self-retrieval; `verify_rff.py` checks RFF-vs-exact error + AUC (target exact-kernel AUC 0.9788) + verdict-band flips; `calibrate.py` regenerates the γ/granularity evidence. (Scripts not executed during scan; cached inputs exist.)

### Gaps / risks / decision-relevant facts
- **Per-query cost is two dense matmuls per *segment*** (encode 4096×10240, then 3744×10240 score). Cost scales with segment count × bank size. Batching segments through `encode` helps.
- **Small-target floor ≈ 10 px** (calibration degrade modes); below ~10 px scores collapse toward the loose band.
- **Pose ambiguity**: `best_pose` is informational only; don't drive control off it without Stage 3.
- **fp16 storage** adds small score quantization; tolerated, but note if tightening thresholds near 0.78.
- **Hard silhouette confusers** (triangle/deltoid) land loose by design → loose-band FPs on kite/bird/triangular shapes over real sky.
- **No background ever enters the representation** — shape-only by construction.
- **`SEED`/`normalize_mask` coupling is the biggest silent-failure risk**: edits require regenerating `bank.npz` + re-validating; mismatches produce plausible-but-wrong scores with no exception.

---

## 2. Spatial Runtime + Evaluation

The per-frame spatial path turns one still frame into graded silhouette detections (SAM → HDC bank), and the evaluation harness measures that exact live path against labeled data to report score separation and threshold recommendations. All matching is shape-only by construction.

### Files

| Path | Purpose |
|------|---------|
| `detect.py` | CLI runtime: SAM segments a frame, every segment queried against `bank.npz`, emits annotated image + JSON. Hosts `pick_device`, `build_sam`, and the MPS float64 monkeypatch. |
| `app.py` | Gradio UI (`127.0.0.1:7860`) over the same path; sliders for SAM quality + HDC thresholds; click-to-load pre-verified demo gallery. |
| `evalcore.py` | Shared, torch-free per-frame measurement core: `score_segments` (pure) + `score_frame` (SAM wrapper); home of `MIN_AREA`/`MAX_FRAC`/`IOU_HIT`. |
| `metrics.py` | Pure numpy scoring: AUC, recall, FPR, strict/loose threshold recommendation, Youden-J. |
| `dataset.py` | `LabeledFrame` + `synthetic_frames`/`real_frames` adapters; pure `parse_labels`. |
| `validate.py` | Validation gate: runs the live path over labeled data, recommends thresholds; report-only. |
| `validation/` | Last gate output: `report.md`, `report.json`, `roc.png`, `score_hist.png`. |

### Key components

**`detect.pick_device(preferred=None)`** (`detect.py:37`) — explicit `--device` wins; else `cuda` → `mps` → `cpu`.

**`detect.build_sam(device, pred_iou=0.7, stability=0.85)`** (`detect.py:49`) — loads `vit_b` from `checkpoints/sam_vit_b_01ec64.pth`, returns a `SamAutomaticMaskGenerator` with **`points_per_side=32`, `pred_iou_thresh=pred_iou`, `stability_score_thresh=stability`, `min_mask_region_area=0`** (`detect.py:52-58`). CLI defaults are lenient 0.7/0.85; `app.py`/`validate.py` default to strict 0.88/0.92 — a default-policy mismatch worth flagging if the CLI is the live driver.

**MPS float64 monkeypatch** (`detect.py:26-30`) — SAM's `ResizeLongestSide.apply_coords` emits float64 point coords the Metal backend can't ingest. At import, `detect.py` wraps it and casts to float32. Module-level side effect of *importing* `detect`; `app.py`/`validate.py` import it solely for this. Must run before any SAM generate on MPS.

**`Bank.query(mask)`** (`hdc.py:87`) — `normalize_mask` → RFF-encode → dot vs all bank rows → argmax → `(score, verdict, best_pose)`. Frozen thresholds STRICT 0.78 / LOOSE 0.48. `None` for empty mask.

**`evalcore.assign_segment(seg_bbox, regions)`** (`evalcore.py:26`) — segment matches a labeled region when `IoU ≥ 0.30` **OR** ≥80% of segment-bbox area is contained in the region; highest-IoU region wins; else background. Containment lets a tiny segment inside a larger labeled box count as a hit.

**`evalcore.score_segments(...)`** (`evalcore.py:47`) — pure: area gate (`MIN_AREA=40`, `MAX_FRAC=0.5`), calls injected `score_fn(mask)`, drops `None`, assigns to regions. **`score_frame`** (`evalcore.py:64`) — thin SAM wrapper (again `points_per_side=32`) delegating to `score_segments` with `bank.score`.

**`metrics`** — `roc_auc` (Mann-Whitney), `recall_at` (operational; denominator includes missed/unsegmented targets), `fpr_at`, `recommend_strict` (smallest cutoff with FPR ≤ target), `recommend_loose` (largest cutoff with recall ≥ target), `youden_j`. NaN on empty; no torch.

**`validate.aggregate`/`build_report`** (`validate.py:25`,`:62`) — one negative unit = max-scoring segment per distractor region + each background segment; targets contribute best per-region score; unsegmented targets = `missed`. Emits a non-reordering warning when `recommended strict < recommended loose` (`:79-87`).

### Data flow
```
frame (RGB) → SamAutomaticMaskGenerator.generate (points_per_side=32 → 1024 prompts)
 → per mask: area gate (40 ≤ area ≤ 0.5·frame_area)
 → Bank.query/score (normalize_mask → RFF encode → dot vs 3,744 rows → argmax)
 → verdict (strict 0.78 / loose 0.48) → sorted candidates → annotated PNG + JSON
```
Eval path identical up to scoring, then `assign_segment` maps each scored segment to target/distractor/background and `aggregate` rolls into target vs negative pools.

### THROUGHPUT FACTS
- **SAM is the dominant, near-fixed per-frame cost.** Every entry point hardcodes `points_per_side=32` (`detect.py:54`, `app.py:38`, `evalcore.py:72`) → 1024-point grid. ViT image encoder runs once (internally resizing long side to **1024 px**), then the decoder runs across all 1024 prompts + NMS. Cost is ~independent of how many real targets exist — paid in full on empty sky.
- **`detect.py` already instruments this** (`:81-105`): prints `"SAM (device): N raw segments in {t_sam:.1f}s | HDC: M candidates in {t_hdc:.2f}s"` — format signals SAM ≈ seconds, HDC ≈ sub-second.
- **HDC is cheap, scales with segment count not pixels.** Per segment: 64×64 normalize + one `(3744×10240)@10240` matvec + argmax. Reducible by batching the per-segment Python loop (`detect.py:89-101`).
- **Fixed**: ViT encode + 1024-prompt decoder. **Reducible**: lower `points_per_side` (trades small-target recall), run SAM every few frames (writeup cadence), motion-ROI proposer to skip full-frame SAM on quiet frames. **None wired into the spatial path today** — always a full-frame 1024-prompt pass.
- `app.py` loads models once; the `detect.py` CLI reloads SAM+bank every invocation (not amortized for streaming).

### Current state
Runs. `bank.npz` (67 MB) + `checkpoints/sam_vit_b_01ec64.pth` (375 MB) present. Prior **synthetic** validation (`validation/report.md`, Jun 17): targets 8, missed 0, **AUC 1.0000**, operational recall strict 0.500 / loose 1.000, distractor FPR 0 at both bands, recommended strict 0.436 / loose 0.678 / Youden-J 0.678, 0 systematic FPs, **WARNING: recommended strict < loose** (independent criteria, not reordered). Interpretation: perfect separation on synthetic, but only half the targets clear the *current* strict 0.78 (deltoid/planform land loose, by design). 8-target synthetic set — not real footage.

### Gaps / risks
- **Small-target recall coupled to `points_per_side`** — 1024 prompts is the only thing proposing ~10-px targets; reducing it drops the smallest drones first. No adaptive/multi-scale prompting; re-validate any downscale.
- **Junk segments in featureless sky** under lenient SAM → loose-band FPs; texture suppresses. CLI defaults lenient (0.7/0.85) vs app/validate strict (0.88/0.92).
- **Threshold-recommendation inversion is structural** — independent objectives can put strict < loose; gate warns, won't reorder; consumers must not assume an ordered band.
- **Recommendations data-thin** (8 targets, tiny negative pool) — illustrative until real Det-Fly imagery via `validate.py --dataset real`.
- **No batching / streaming amortization** — per-segment loop, full-frame SAM every call, SAM reloaded per CLI invocation. First throughput levers; none implemented here.

---

## 3. Temporal Subsystem (tracking)

A composed VSA tracker turning the single-frame detector into a multi-frame tracker with a tentative→confirmed lifecycle and novel-ROI emission. Built on vendored MAP VSA (`vsa.py`); pure NumPy on the tracker side (no torch/SAM import — `temporal.py:6`).

### Files

| Path | Purpose |
|---|---|
| `vsa.py` | Vendored VSA primitives, verbatim from HLDEO @ `bf0bc6b`. Only MAP family + `cosine_matrix`/`make_level_vectors`/`encode_batch_map`/`make_rng` used downstream. |
| `motion.py` | `MotionProposer` — pre-SAM frame-diff ROI proposer (running bg → connected components → boxes). |
| `synth_video.py` | Synthetic animated render sequences (constant-velocity trajectories) + ground-truth tracks; three scenarios. |
| `temporal.py` | `TrackManager`, `TemporalDetection`, `Track`, `feature_columns`, lifecycle + association. |
| `temporal_eval.py` | Report-only synthetic tracking accuracy → `temporal_eval/`. |
| `track_video.py` | Full temporal e2e entry point (motion ROI + full-frame SAM → bank → `TrackManager`). |
| `temporal_eval/` | Present: `report.json`, `report.md` (run 2026-06-17). |

### Key components
**`TrackManager` params** (`temporal.py:72-75`): `W,H`, `dim=4096`, `levels=16`, `assoc_thr=0.5`, `gate_radius=120.0`, `promote_hits=3`, `max_misses=5`, `budget=256`, `seed=7`, `use_shape_token=True`. Builds 8 role vectors + a 16-level MAP book + a tie-break vector from the seeded RNG. The VSA space (`dim=4096`) is **separate** from the RFF bank's 10,240-D space.

**Lifecycle** (`temporal.py:54-70`,`147-162`): tracks start `tentative`. Two counters: `hits` (kinematic associations, any stage) and `evidence` (**SAM loose/strict only**, gated by `_is_sam_evidence` `:33-36`). Promotion to `confirmed` requires `evidence >= promote_hits` (3). **Motion proposals and SAM REJECTs can spawn/continue tracks but never promote.** `score_best`/`verdict_best` track best SAM score.

**Association vs evidence** — distinct: association (gating + prototype strengthening when cosine `sim ≥ 0.5`) happens for any in-gate detection; evidence (promotion) only for SAM matches.

**`feature_columns`** (`temporal.py:39-51`), clipped [0,1]: `[cx/W, cy/H, w/W, h/H, w/(w+h)]` + 3 pose cols `[(yaw%360)/360, (pitch+90)/180, (roll%360)/360]`; pose cols = `UNKNOWN_POSE=0.5` if pose missing. Degenerate bbox raises.

**`MotionProposer`** (`motion.py:14-44`): grayscale mean of RGB; running bg, first frame seeds bg → `[]`; `diff=|g-bg|`, `mask=diff>25.0`, exponential bg update `alpha=0.05` after differencing; `scipy.ndimage.label`+`find_objects` → boxes filtered by shared `MIN_AREA`/`MAX_FRAC`.

**`synth_video` scenarios** (`:38-51`): `pan` (1 drone), `appearance` (2nd enters frame 6 — novelty test), `crossing` (opposing tracks). ONE stable background per clip (`:64-66`) so differencing isolates drones.

### Data flow
Per frame in `track_video.py:62-70`, `TrackManager.update()` is called **twice**: (1) motion boxes as `"motion"` detections; (2) full-frame SAM segments → bank query → `"sam"` detections with score/verdict/pose. Inside `update` (`temporal.py:102-145`): in-gate (detection,track) pairs scored by `cosine_matrix`, greedily assigned **one-to-one** by descending similarity; unassigned detections spawn tracks (each appending its bbox to `self._rois`, read by `tm.rois()`). Per-frame misses idempotent across the two calls via `last_missed_frame`. `_enforce_budget` evicts only **tentative** tracks; confirmed never budget-evicted.

### THROUGHPUT FACTS
`track_video.py:5-10` is explicit: **SAM runs FULL-FRAME every frame** as discovery anchor; the `tm.rois()`-to-crop-SAM optimization is "intentionally NOT done here … favors correctness over the SAM-cost saving." Confirmed: `_sam_detections` calls `gen.generate(frame)` whole-frame every iteration (`:28,66`); `tm.rois()`/`rois_before` only logged (`:65,68`).

**Motion-only inter-beat tracking is feasible from the current API**: `update` already accepts pure `"motion"` detections and will associate/continue/spawn tentative tracks from motion alone (`:102-133`). `tm.rois()` exposes the crop boxes the optimization needs. **Missing piece is purely orchestration** — there's no "run SAM every N frames" cadence and nothing consumes `tm.rois()` to scope `gen.generate`. Caveat: promotion still needs SAM evidence, so motion-discovered tracks stay tentative until a SAM beat confirms.

### Current state
`track_video.py` runnable over synthetic scenarios (needs SAM weights + `bank.npz` + `renders/`); untracked `track_video_out.json` at repo root indicates it's been run. `temporal_eval/` current (2026-06-17): the eval drives `TrackManager` from **GT-derived, jittered, SAM-labeled** detections (tracker isolation, **no real SAM** — `:60-72`). Results across all 3 scenarios: **0 ID switches, recall 1.00, mostly-tracked, promote latency 2.0 frames, novelty_hit=True** for `appearance`. The tracker spine is verified correct **in isolation**; end-to-end detection accuracy through real SAM is not measured.

### Gaps / risks
- **Throughput is the headline open decision** (above) — hooks exist, it's glue not redesign.
- **Eval is GT-fed, not SAM-fed** — injects perfect-recall jittered boxes at fixed `score=0.85, verdict=MATCH_STRICT`; the 0-ID-switch/recall-1.0 numbers reflect association quality, not end-to-end performance under SAM misses/FPs. No real-video accuracy path.
- **Two separate HD spaces** — VSA MAP `dim=4096` vs RFF `dim=10,240`; tracker re-encodes 8-col geometry+pose, does not reuse the silhouette hypervector; pose features inherit the symmetry ambiguity.
- **Promotion depends entirely on SAM verdicts** — drop SAM beats for throughput and nothing promotes. Any cadence change must preserve periodic SAM beats.
- **Fixed-pixel gating** (`gate_radius=120.0` at 1280×720) not scale-aware; `max_misses=5` couples persistence to SAM cadence.
- `vsa.py` is a verbatim vendored copy ("DO NOT EDIT" + checksum test); only a slice of its API is exercised.

---

## 4. Web Console + Backend (live demo path)

### Files

| Path | Purpose |
|---|---|
| `server.py` | FastAPI backend wrapping the real pipeline (motion → SAM → HDC → tracker) over JSON; also serves the console. |
| `console/Drone Detection Console.dc.html` | The browser console — a Design Component (`x-dc` template + `DCLogic` subclass). Whole app (state, transport, video upload, panels) lives in `<script data-dc-script>`. |
| `console/support.js` | Vendored `dc-runtime` ("do not edit"); boots React 18.3, compiles the template. No detector logic. |
| `console/make_explain.py` | Offline precompute: POSTs the 8 demo PNGs to `/api/detect`, NMS-dedupes + caps to verified count, writes `assets/explain/<scene>.json` so demo-scene clicks show the A/B instantly (no live ~7.5 s SAM). |
| `console/make_assets.py` | Offline asset gen: copies `demo_scenes/*.png` → `assets/scenes/`; writes tight-cropped silhouette thumbnails (alpha of `renders/`) → `assets/sil/`. |
| `console/README_demo.md` | STANDBY vs LIVE modes, API contract, setup. |

**Asset inventory:** `scenes/` = 8 PNGs; `sil/` = 67 silhouette thumbnails (56 yaw×pitch at roll 0 + 11 roll-strip); `explain/` = 8 precomputed JSON. The `r/`,`roll/` subdirs are empty (vestigial).

### Backend (`server.py`)
Loads once at startup (`:45-51`): `DEVICE = detect.pick_device()` (MPS here), `BANK = Bank.load("bank.npz")`, `GEN = detect.build_sam(DEVICE, pred_iou=0.86, stability=0.9)` — **server hardcodes 0.86/0.9** (stricter than `detect.py` 0.7/0.85), **not request-tunable**. Importing `detect` installs the MPS monkeypatch.

| Method | Path | Input | Output |
|---|---|---|---|
| GET | `/api/state` | — | `{device, bank:{airframes[], total_views, dim, gamma, canon, strict, loose, grid}}` |
| POST | `/api/detect` | `image` | `{width,height,motion:[],segments:[…],tracks:[]}` (single frame, no temporal) |
| POST | `/api/track/start` | — | `{session}` |
| POST | `/api/track/frame` | `frame`,`session`,`index` | `{index,width,height,motion,segments,tracks}` |
| GET | `/`,`/support.js`,`/assets/*` | — | serves console/JS/assets |

CORS wide open. A `segments[]` entry: `{bbox, area, score, verdict, pose, polygon, explain}`; area-gated `MIN_AREA=40`/`MAX_FRAC=0.5`, sorted score-desc. `_segments` (`:193-217`) = `GEN.generate(arr)` full-frame SAM → `BANK.query` each mask → `explain` for non-REJECT.

**Explain plumbing:** `explain_mask` runs the shared HDC path and returns `{score,verdict,pose,bank_index,canonical_png,matched_png,hv_preview}`. `_filled_roi_mask` = the **no-SAM baseline** (solid bbox rectangle). `_explain_ab` runs SAM silhouette + filled-ROI box through the identical HDC path → `{sam,no_sam,delta_score}` — **demonstrates the value SAM/silhouette adds to the cosine score, per candidate.**

**Session/tracker state:** `SESSIONS` = process-global `sid → {motion, tracker, history, frame}`; `TrackManager(w,h)` lazy per session; 30-point center history per track. **In-memory, never evicted; single shared generator — no concurrency safety.**

### Frontend video-upload flow — `onVideo` (`:645-685`)
1. If not `live`, prompt to connect; bail if still not. 2. Decode into off-DOM `<video>`. 3. **Sampling: `fps=3`, `maxF=min(40, ceil(duration*3))`** → ≤40 frames @ 3 fps. 4. **Target width `≤960 px`**, JPEG q=0.85. 5. `POST /api/track/start` once. 6. **Loop, strictly sequential** (`await` per frame): seek → draw → `POST /api/track/frame`; each response normalized via `normFrame`, `setState` re-renders after every frame. **One fetch error aborts the whole run.** Browser holds up to 40 base64 frame images in state.

### THROUGHPUT FACTS (central bottleneck)
Live path runs **full-frame `SamAutomaticMaskGenerator.generate()` per posted frame** (`server.py:195`), `points_per_side=32` on ViT-B/MPS. `make_explain.py:4` documents per-frame SAM as **~7.5 s**. Frames posted **sequentially** → wall-clock ≈ frames × per-frame SAM:
- ~3 s clip (~10 frames): **~75 s**.
- Cap 40 frames × ~7.5 s ≈ **~300 s (~5 min)** for ≥~13 s source.

SAM dominates entirely (motion ~1 ms, HDC sub-second, explain negligible). **No batching, no frame-skip, no caching, no parallelism.** The cheap motion-ROI stage is computed and fed to the tracker but **not used to crop/limit SAM**.

### Spatial / temporal presentation
Two modes: `pipeline` and `bank`. **Spatial** (pipeline mode): 4-card stage rail (Motion/Segmentation/HDC/Tracking) with layer toggles incl. SAM-vs-BOX bank-input switch; SVG overlay (motion boxes, SAM polygons, HDC colored bboxes — strict green/loose amber/reject grey-dashed); candidate cards (verdict chip, score gauge, pose thumbnail snapped to nearest 45°/30°); inspector showing the SAM-vs-no-SAM A/B (input canonical 64×64, matched render, both scores, `delta_score`, BOX→SAM transition, 48-bar hypervector preview). **Temporal:** track polylines (confirmed solid-green/tentative dashed-grey), tracking stage card, a per-frame timeline strip (live from `liveFrames`, or canned `trackRun` from `track_video_out.json` in standby). **Bank mode** is fully offline/real: yaw×pitch pose-sphere grid, roll strip, airframe list (Shahed active + 2 empty slots), score scatter of the 8 demo scores vs cutoffs.

### Current state
`server.py` parses cleanly; deps declared; `bank.npz` + checkpoint present — startup *expected* to work (not run live during scan). **Console works in STANDBY with zero backend** (8 verified scenes, precomputed explain, canned track log, full bank explorer — all real artifacts); `connect()` probes `/api/state` (1.4 s timeout) and flips to LIVE if reached. **Live video requires the backend up** and takes minutes per real clip.

### Gaps / risks for a reliable stage demo
1. **Bottleneck is structural, not UI-tunable** — full-frame 32-pps SAM per frame, serial, ~7.5 s, up to ~5 min. Single biggest stage risk.
2. **STANDBY is the safe demo** — fully real and instant; LIVE upload impressive but fragile under time pressure.
3. **One fetch error aborts the entire run** — no retry/resume.
4. **Sessions never evict; single shared SAM/tracker** — no concurrency safety (risk if URL shared).
5. **No result cache** — re-uploading the same clip pays full cost again.
6. **Hardcoded server SAM thresholds (0.86/0.9)** — can't loosen for fog live without editing `server.py:50`.
7. Frontend holds up to 40 base64 frames — heavy but bounded.
8. Pose readout snaps to nearest thumbnail; ambiguous up to the symmetry group — fine for viz, not precise attitude.

All paths are real pipeline code (no fabricated detections); the only canned data are the embedded demo-scene scores and the `trackRun` log, both from real prior runs.

---

## 5. Demo-Scene Generation + Tests

### Files
- `make_demo_scenes.py` — builds 8 pre-verified gallery scenes (renders composited on procedural skies + bird distractors), verifies each through the real SAM→HDC path; exits non-zero on any miss.
- `demo_scenes/` — 8 PNGs + `scenes.json` (captions, recommended sliders, verified scores). Consumed by `app.py`'s gallery.
- `tests/` — 11 pytest files; pure-helper unit tests only (no SAM/torch, no bank inference).

### SCENES roster (`make_demo_scenes.py:150-197`; scores from `scenes.json`)
`CLEAR_SLIDERS` = pred_iou 0.88 / stability 0.92; `FOG_SLIDERS` = 0.70 / 0.85; both strict 0.78 / loose 0.48.

| Scene | Condition | Sliders | Expect → Verified |
|---|---|---|---|
| `clear_strict` | clear sky, mid drone (110 px) | CLEAR | strict → 0.848 |
| `clear_birds` | clear sky, 4 birds + drone (80 px) | CLEAR | strict → 0.843 |
| `overcast_birds` | overcast, 4 birds + drone (85 px) | CLEAR | strict → 0.855 |
| `fog_loose` | fog 0.55, drone (70 px); lenient SAM | FOG | loose → 0.696 |
| `tiny_target` | ~32 px target (range floor) | FOG | loose+ → 0.709 |
| `birds_only` | 5 birds, no drone | CLEAR | (none) → all reject |
| `two_drones` | two poses (85/65 px) | CLEAR | strict, loose+ → 0.868, 0.678 |
| `hard_pose` | near-edge-on pose (70 px) | CLEAR | loose+ → 0.698 |

`"loose+"` = loose-or-strict. The roster deliberately spans all three verdict outcomes.

### build_scene pipeline (`:218-235`)
1. **Background** (`pick_background` `:200-216`): real photo if `--backgrounds DIR`, else procedural `sky_clear` (blue gradient + faint grid noise) or `sky_overcast` (gray gradient + blurred low-freq noise).
2. **Fog** (`apply_fog` `:66-70`): blends toward `FOG_COLOR=[205,206,210]` by `strength` + `GaussianBlur(fog_blur)`.
3. **Drone composite** (`composite_drone` `:84-107`): crop render to alpha bbox, scale (LANCZOS) so tight bbox = `width_px` wide, optional RGB blend toward fog gray + alpha fade (`alpha *= 1 - 0.35*fog`), `GaussianBlur(0.6)` only when `nw≥40` (blur is proportionally destructive on small targets), paste via alpha. Returns tight bbox = GT region.
4. **Birds** (`draw_birds` `:110-132`): tiny dark double-arc gulls (10–18 px) with a 50-attempt rejection sampler against drone keep-out boxes.

Per-scene knobs `sky_amp`/`sky_blur`/`fog_blur` exist for the **featureless-sky junk-segment problem** (`:52-58`,`166-168`): under lenient SAM, junk segments appear in flat regions, so `fog_loose` pins more cloud texture; strict scenes use a smoother sky.

### Degradation capabilities
**Supported (stills only):** fog (arbitrary strength + blur + per-drone luminance/alpha attenuation), blur (fixed 0.6 on drones ≥40 px; tunable on sky/fog), contrast/luminance (overcast gradient, fog lifts blacks), scale/"far" (`width_px`; `tiny_target` ≈ 32 px floor).
**Missing (decision-relevant):** no real sensor noise (Gaussian/Poisson/shot/JPEG); no motion (motion blur/handshake/scintillation); **no video** (emits single PNGs only — `synth_video.py` makes clips but applies no fog/noise/blur); no rain/glare/flare distractors (only procedural birds).

### Verification discipline (`:238-301`,`323-367`)
`verify_scenes` imports torch/SAM **inside** the function (pure helpers stay unit-testable) + imports `detect` for the monkeypatch. Each scene runs the real path with its own pred_iou/stability → `score_segments` vs `bank.npz`; a region's verdict = **max** over assigned segments. **Two failure modes raise:** (a) any distractor/background segment above reject; (b) a target outside its band or unsegmented. **Atomic publish:** built+verified in a TemporaryDirectory, moved to `--out` only after all pass — a failed rerun can't clobber a verified scene. `--backgrounds DIR` swaps procedural skies for real photos through the identical verify path (synthetic→real seam; shares `evalcore` with the validation gate).

### Tests (`tests/`)
Pure, torch/SAM-free. `test_demo_scenes.py` (sky determinism, fog pull-to-gray, composite width/placement, birds, `band` thresholds, roster sanity, `write_scenes_json` merge/drop). `test_evalcore.py` (`bbox_iou`, `assign_segment`, `score_segments` gating). `test_hdc_score.py` (toy dim-128 `RFFEncoder`/`Bank` — only HDC test, not `bank.npz`). `test_metrics.py`, `test_aggregate.py`, `test_dataset.py`. Temporal: `test_motion.py`, `test_synth_video.py`, `test_temporal.py`, `test_temporal_eval.py`, `test_vsa.py` (incl. vendored-body checksum guard).
**Gaps:** no test exercises the real SAM→`bank.npz` path or `verify_scenes`; no assertion on published `demo_scenes/*.png`/`scenes.json`; `app.py`/`detect.py`/`track_video.py` untested. End-to-end correctness rests on the non-CI `make_demo_scenes`/`validate.py` gates.

### Current state + facts
Generator is mature and self-gating for **stills** (8 scenes verified, seeded-reproducible, atomic publish). A **live-video demo needs new capability**: no module produces degraded *video* (fog/noise/far clips) without new code. The featureless-sky behavior is load-bearing and empirically tuned. Test suite is CI-friendly but validates only pure helpers.

---

## 6. Design Docs, Specs & Project State

### Authoritative vision (writeup + CLAUDE.md)
`Writeup - Drone Detection.docx` frames the system as an **orthogonal, shape-based complement** to a conventional detector — binary "does this segment look like the airframe?" similarity, not multi-class classification — targeting where YOLO-style detectors degrade (few-pixel, motion blur, low-contrast, weather). Three-stage runtime:
1. **Stage 1 — class-agnostic segmentation** (SAM every few frames; scale-normalize removes distance + implicit denoise). **Built** (`detect.py`).
2. **Stage 2 — HDC bank matching** (one RF-kernel encoder, dot products). **Built** (`hdc.py`/`build_bank.py`/`bank.npz`). **Deliberate divergence:** the writeup describes clustered/bundled memories refined by OnlineHD retraining; calibration found bundling strictly *worse* (AUC 0.98 fine vs 0.58 for 90° bundles), so the shipped bank is **fine-grained, no bundling, no OnlineHD**.
3. **Stage 3 — structural alignment** (3D wings/nose/tail pose-lock overlay, candidates only). **NOT built.** Closest artifact = the console's silhouette-vs-canonical A/B (`server.py` `_explain_ab`, untracked `console/make_explain.py`) — an **interpretability surrogate, not 3D registration.** Treat Stage 3 as effectively missing for demo claims.

**Threshold-graded matching** (strict 0.78 / loose 0.48, one bank, one encoder, two cutoffs on one score) — **fully built**.

### Invariants & rejected designs
Frozen (CLAUDE.md + `2026-06-15-northstar-architecture-design.md:170-177`): **shape only**; **one encoder**, `normalize_mask` bit-identical both paths; **scale-norm identical** train/runtime; **dot-product-cheap**; frozen γ=2.0 / D=10,240 / 64×64 / SEED (changing any orphans `bank.npz`).
**Explicitly rejected:** the slides' inclusive/moderate/exclusive **multi-bank** fidelity idea — fidelity is a runtime threshold knob on one score, never multiple banks/kernel variants (bundling lowers discrimination at every γ). The north-star spec also **rejects a parallel conventional detector** (`:26-29`,`:42`) — single-sensor, HDC-centric — narrowing the writeup's "two paths in parallel" into one principle extended three ways (temporal, confirmation, multi-airframe).

### Specs & plans (all marked "Approved (brainstorming session)")
| File | Specifies | Status |
|---|---|---|
| `specs/2026-06-12-demo-v1-design.md` | Live gallery: `make_demo_scenes.py` + `gr.Examples`. | **Implemented.** |
| `plans/2026-06-12-demo-v1.md` | TDD plan for above. | Implemented. |
| `specs/2026-06-15-northstar-architecture-design.md` | **Vision artifact** (no code): multi-airframe bank, tracker/temporal fusion, dual front end (spatial + temporal/SR), Stage 3, validation gate. | **Vision only.** Of its scope: gate **built**, temporal **built (prototype)**; multi-airframe, SR, Stage 3 **not built**. |
| `specs/2026-06-17-validation-gate-design.md` | Report-only gate: `LabeledFrame` + adapters, `evalcore`, `metrics`, `validate.py`. Real adapter = data-drop seam. | **Implemented** (synthetic-only data; validates mechanics, not synthetic→real gap). |
| `plans/2026-06-17-validation-gate.md` | TDD plan (7 tasks). | Implemented. |
| `specs/2026-06-17-temporal-path-design.md` | VSA temporal subsystem (vsa/motion/temporal/synth_video/eval/track_video); SR deferred. | **Implemented as prototype** — synthetic/untrusted until real-data gate passes. |
| `plans/2026-06-17-temporal-path.md` | TDD plan (7 tasks). | Implemented. |

No spec yet for super-resolution or Stage 3.

### Git / working-tree state
- **Branch** `northstar-vision` (others: `master`, `demo-v1`).
- **Recent arc:** coherent spec→plan→build across validation gate → temporal path → ending at **`8f24caa` SILHOUETTE-MATCH web console + FastAPI backend**, which the dirty tree builds on.
- **Uncommitted:** (a) **device-routing refactor — done, ready to commit independently**: new `detect.pick_device()` (CUDA>MPS>CPU), every entry point re-pointed (`server.py`/`track_video.py`/`validate.py`), `--device` docs updated. (b) **Web-console explainability — in progress**: ~+113 lines in `server.py` (`explain_mask`/`_explain_ab`/etc.) + ~+251 lines in the `.dc.html`, plus untracked `console/make_explain.py` + `console/assets/explain/*.json` (8). (c) Untracked report outputs (`temporal_eval/`, `validation/`, `track_video_out.json`), `.DS_Store`. Minor `app.py`/`make_demo_scenes.py` edits.

### Decision-relevant facts
1. **Stage 3 doesn't exist as written** — the A/B overlay is interpretability, not structural-alignment confirmation.
2. **Everything is synthetic** — gate validates mechanics, not the synthetic→real gap ("high target scores partly confirm the renderer matches itself"); temporal is self-labeled prototype. Det-Fly real-data drop is the gating step before any "works on real imagery" claim.
3. **Bank diverges from the writeup on purpose** (fine-grained) — reconcile in any presentation.
4. **Multi-airframe unbuilt** — Shahed-only, no ambiguity/margin state.
5. **SR + dual-front-end temporal branch carry an un-cleared shape-leak guardrail** — SR is candidate-localizer-only until proven through the gate. No SR code exists.
6. **Device-routing change is complete and safe to commit independently** of the console work.

*Note: `Slides - Drone Detection.pptx` has no extractable text (image/diagram-only slides).*
