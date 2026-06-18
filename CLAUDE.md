# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Current State

Early implementation stage. Contents:

- `Writeup - Drone Detection.docx` — the authoritative technical writeup (extract text with `textutil -convert txt -stdout "Writeup - Drone Detection.docx"`)
- `Slides - Drone Detection.pptx` — accompanying slide deck
- `render_sweep.py` — Blender headless script that renders the airframe across a yaw/pitch/roll grid; the PNG **alpha channel is the silhouette mask** (no segmentation of renders needed)
- `iranian-shahed-136-military-drone/` — 3D model (OBJ in `source/`), CC Attribution license from Sketchfab — credit the author in any distribution
- `renders/` — generated ground truth: 3,744 RGBA views (15° yaw × 15° pitch × 30° roll, 512×512) + `manifest.csv` mapping each filename to its exact pose
- `hdc.py` — canonical matching-engine module: `normalize_mask` (the train/inference-shared normalization — must stay bit-identical on both paths), `RFFEncoder`, `Bank` (query returns score + strict/loose verdict + best pose)
- `calibrate.py` — γ sweep + bank-granularity comparison in exact-kernel space; outputs `calibration/` (plots, cached features)
- `verify_rff.py` — confirms finite-D RFF matches exact kernel
- `build_bank.py` — encodes all renders into `bank.npz` (fine-grained, one memory per view) + self-retrieval check
- `bank.npz` — production bank: 3,744 × 10,240 fp16
- `detect.py` — runtime path: SAM (ViT-B, `checkpoints/sam_vit_b_01ec64.pth`) segments a frame, every segment is queried against the bank, output is annotated image + JSON. Includes an MPS float64 monkeypatch for SAM's coordinate transform — keep it (app.py imports detect to get it).
- `app.py` — Gradio UI (`uv run python app.py` → http://127.0.0.1:7860): image upload, sliders for SAM quality + HDC thresholds, annotated image + candidate table. Models load once at startup. Includes a click-to-load gallery of the pre-verified demo scenes (each example also presets the sliders to that scene's recommended values); gallery is omitted gracefully if `demo_scenes/` is absent.
- `make_demo_scenes.py` — composites renders onto procedural skies (+ procedural bird distractors), then verifies every scene through the real SAM→HDC path and exits non-zero on any miss; writes `demo_scenes/` (PNGs + `scenes.json` with captions, recommended sliders, verified scores). Per-scene `sky_amp`/`sky_blur`/`fog_blur` exist because lenient SAM hallucinates junk segments in *featureless* sky — fog scenes need some cloud texture, strict-threshold scenes want smoother skies.
- `evalcore.py` — shared per-frame measurement core: `score_segments` (pure: assign each SAM segment to a labeled region + score via injected fn) and `score_frame` (SAM wrapper). The demo gate and the validation gate share this one path.
- `metrics.py` — pure scoring metrics (AUC, operational/segmentation recall, FPR, strict/loose threshold recommendation, Youden-J).
- `dataset.py` — `LabeledFrame` + adapters: `synthetic_frames` (the SCENES roster) and `real_frames` (image dir + `labels.json`); `parse_labels` is pure.
- `validate.py` — validation gate: runs the live path over labeled data, reports score-distribution separation + recommended thresholds + systematic false positives to `validation/`. Report-only (never edits thresholds).
- `vsa.py` — vendored VSA (Vector Symbolic Architecture) HDC from HLDEO (`detector_backend/benchmark/hdc.py` @ bf0bc6b), body verbatim + provenance header. MAP family primitives used by the temporal subsystem; distinct from the RFF `hdc.py`.
- `motion.py` — pre-SAM frame-difference ROI proposer (running background → connected components).
- `synth_video.py` — synthetic video from animated renders (+ ground-truth tracks); scenarios pan/appearance/crossing.
- `temporal.py` — VSA `TrackManager`: encodes detections (8-col geometry+pose), gated one-to-one association via constant-velocity prediction, deterministic accumulator prototypes, tentative→confirmed lifecycle, novel-ROI emission.
- `temporal_eval.py` — report-only synthetic tracking accuracy (ID switches) → `temporal_eval/`.
- `track_video.py` — full temporal-path e2e on a frame sequence (motion ROI + SAM → RFF bank → VSA tracker).
- `demo_scenes/` — 8 pre-verified gallery scenes (strict/loose/reject stories) used by app.py
- `tests/` — pytest unit tests for the scene-generator helpers (no SAM/torch import)

## Calibrated design decisions (empirical — see calibration/)

- **γ = 2.0, D = 10,240, 64×64 canonical masks, L2-normalized input.** Encoder spec frozen in `hdc.py` constants; `SEED` must never change after a bank is built (queries must use the same projection).
- **Fine-grained bank wins**: bundling views into coarse memories (slides' inclusive/moderate/exclusive multi-bank idea) strictly *lowers* discrimination at every γ (AUC 0.98 fine vs 0.58 for 90° bundles). One memory per view; no bundling; OnlineHD refinement therefore unnecessary.
- **Thresholds: strict 0.78, loose 0.48** (γ=2). Deltoid/triangle shapes intentionally land in the loose band ("track & re-query"); birds/blobs reject cleanly. ~10-pixel targets are the practical range floor.
- ~1,188 views have pose-equivalent duplicates (Euler degeneracy + bilateral symmetry → identical masks). Harmless for detection; pose readout is ambiguous up to the silhouette symmetry group.

## Environment

All packaging is handled by **uv** (`pyproject.toml` + `uv.lock`, Python pinned to 3.12 native arm64). `uv sync` recreates the environment; run everything with `uv run python <script>`. Do NOT use the system Python or Homebrew Python directly — both have x86_64/Rosetta issues on this machine.

SAM segment-quality thresholds (`--pred-iou`, `--stability`) are an environment-policy knob: strict values (0.88/0.92) suppress junk segments in featureless sky; lenient defaults (0.7/0.85) are for fog/low-contrast where real targets segment poorly.

## Commands

```
# render sweep (Blender 4.5 at /Applications/Blender.app, `blender` on PATH)
blender --background --python render_sweep.py -- \
  --model iranian-shahed-136-military-drone/source/base.obj --out renders \
  [--yaw-step 15] [--pitch-step 15] [--roll-step 30] [--res 512]

uv run python calibrate.py     # γ sweep (uses calibration/features.npz cache)
uv run python verify_rff.py    # RFF-vs-exact-kernel verification
uv run python build_bank.py    # encode renders -> bank.npz + self-check

# runtime detection (SAM -> HDC), annotated output + JSON
uv run python detect.py --image frame.png --out annotated.png \
  [--json results.json] [--pred-iou 0.88 --stability 0.92] [--device mps|cpu]

uv run python make_demo_scenes.py [--only NAME] [--backgrounds DIR]  # rebuild + verify demo scenes
uv run python validate.py --dataset synthetic    # validation gate on SCENES
uv run python validate.py --dataset real --dir <d> --labels <labels.json> \
  [--target-fpr 0.01 --target-recall 0.95]       # real-imagery seam
uv run python temporal_eval.py            # synthetic tracking accuracy report
uv run python track_video.py --scenario crossing --n-frames 6   # full temporal e2e
uv run python -m pytest            # unit tests (scene-generator helpers)
```

Any implementation work should follow the architecture in the writeup, summarized below. Read the writeup itself before making design decisions; this summary is a map, not a replacement.

## Project: Segmentation-Driven Hyperdimensional Pattern Matching for Drone Detection

A shape-based detection pipeline for small, fast, low-observable drones (Shahed-136 class) that **complements** (does not replace) a conventional fine-tuned object detector. Both paths run in parallel; either can raise a detection. The core framing is binary similarity search against a memory of known silhouettes, not multi-class classification.

### Three-stage runtime pipeline

1. **Class-agnostic segmentation** (e.g., Segment Anything) runs every few frames. Each segment is scale-normalized to a canonical resolution before encoding — this is what removes distance/scale from the problem entirely.
2. **HDC memory bank matching.** The normalized silhouette is encoded into a hypervector with a single random-Fourier-feature (RF kernel) encoder following the OnlineHD scheme, then scored against the bank via dot products. Lightweight, edge-deployable.
3. **Structural alignment** against the 3D airframe model for confirmation and operator-facing interpretability (wings/nose/tail overlay visualization). Only runs on candidates that clear threshold.

### Offline bank construction

- The 3D airframe model is used **only** as a generator of 2D views — never matched against directly.
- Render on plain white background across a dense 3-axis rotation sweep, at a **single distance** (scale normalization makes distance bands unnecessary). Segment each render → silhouette ground truth. Color/texture/lighting discarded by construction.
- **No background compositing** — deliberate. Backgrounds never enter the representation at training or inference.
- Encode all silhouettes with the **one** shared encoder; cluster views (by angular sector or in hypervector space); bundle each cluster into a memory hypervector. The bank is hundreds-to-thousands of hypervectors, not one.
- Run the OnlineHD iterative retraining pass (re-query every ground-truth silhouette, adjust memories) until the bank reliably retrieves all training silhouettes — bundling is lossy and saturates without this.

### Threshold-graded matching (key design decision)

Matching fidelity is a **runtime knob**, not an encoding-time choice. One bank, one encoder; two thresholds evaluated simultaneously on the same continuous score:

| Strict | Loose | Interpretation |
|--------|-------|----------------|
| Match | Match | High confidence: airframe of interest |
| No match | Match | Drone-like object; track and re-query |
| No match | No match | Reject |

Clear weather → strict cutoff is authoritative. Fog/rain/clutter/few-pixel targets → loose cutoff is the primary signal. Do **not** introduce multiple banks or kernel-variant encodings to control fidelity — that is an explicitly rejected design (kept only as a possible follow-on if strict-end separation proves insufficient).

### Invariants to preserve in any implementation

- Matching operates on segment **shape only** — no color, texture, or background information may leak into the representation.
- One encoder for the entire bank, in training and at inference.
- Scale normalization is applied identically to rendered ground truth and runtime segments.
- The matching engine must stay dot-product cheap (edge deployment on sensor platforms is a requirement).
