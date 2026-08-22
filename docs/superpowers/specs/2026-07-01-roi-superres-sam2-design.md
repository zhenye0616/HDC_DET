# ROI Super-Resolution SAM2 Pipeline — Design

> **Historical / superseded.** The ROI crop-super-resolution path described
> here was removed in the 2026-07-11 lean-down. It must not be treated as the
> current runtime; see `AGENTS.md`.

**Date:** 2026-07-01
**Status:** Approved (quality-first mandate)

## Goal

Maximize detection/identification quality for small aerial targets. Today SAM2
encodes the full frame at a fixed internal 1024², so a 40px drone receives ~4%
of the encoder's attention and produces blocky masks that make HDC scores
noisy. The redesign gives SAM2 a super-resolved crop of each motion ROI so the
target occupies most of the encoder input, and feeds the resulting high-res
silhouette to HDC/point matching.

## Decisions (made with user)

1. **SR method:** crop-zoom with a pluggable upscaler. Default = Lanczos
   interpolation (no new deps, no hallucination, deterministic). Optional
   Real-ESRGAN backend selected by `HDC_SR_BACKEND=realesrgan`, falling back
   to Lanczos with a warning when unavailable. A/B learned SR on Det-Fly
   before trusting it.
2. **Latency:** quality first. ~2–2.5 FPS on MPS is acceptable (video jobs are
   offline batch analysis). All quality levers stay on: 3 prompt variants,
   multimask, fp32, up to 3 SR crops per beat frame.
3. **Point match placement:** strictly **after SAM2**. Its input is the SAM2
   mask contour — there is nothing to match before SAM2 runs — and at ~0.1ms
   per mask there is no latency case for threading it alongside the ~150ms
   SAM2 stage. It stays the HDC-REJECT rescue/verifier and now consumes the
   sharper super-resolved silhouette. Also enabled in the CLI (previously
   server-only).
4. **Motion front-end:** unchanged. `MotionROITracker` already handles camera
   movement (optical-flow affine stabilization + dual world/screen-space
   backgrounds, pan/overlay suppression covered by tests).

## Architecture

```
frame → MotionROITracker (unchanged, camera-stabilized)      every frame
      → per ROI (≤3, beat frames):
          context-expand ROI → crop frame
          → Upscaler (Lanczos ×4 default | Real-ESRGAN) capped at 1024 long side
          → SAM2 encode crop (set_image_batch when available, else per-crop)
          → predict with the same 3 prompt variants, coordinates in crop space
          → per candidate:
              hires mask (crop space)  → HDC bank match + point match
              frame mask (downscaled, pasted at crop offset)
                                       → area gate, bbox, polygon, dedupe, temporal
      → temporal tracker (unchanged)
```

## Components

### `roi_zoom.py` (new)

- `LanczosUpscaler(scale=4, max_long_side=1024)` — `upscale(crop_rgb) ->
  np.ndarray` (uint8 RGB). Effective scale = `min(scale, max_long_side /
  long_side)`; returns the crop unchanged when already at/above the cap.
- `RealESRGANUpscaler` — optional; import-guarded.
- `build_upscaler()` — reads `HDC_SR_BACKEND` (`lanczos` default); any backend
  failure warns and returns `LanczosUpscaler`.
- Pure image-in/image-out; no SAM2/HDC knowledge. Callers derive the applied
  scale from output/input shapes (handles non-integer capping exactly).

### `sam2_guided.py` (extended)

- `MotionGuidedSAM2(..., upscaler=None)`. `upscaler=None` keeps the current
  full-frame path byte-for-byte (existing tests unchanged).
  `build_motion_guided_sam2(..., zoom=True)` wires `build_upscaler()` in; the
  runtime (server + CLI) enables zoom by default, `HDC_SAM2_ZOOM=0` disables.
- Zoom path per ROI:
  - context crop = prompt ROI expanded by `zoom_context_frac=0.5` of
    `max(w, h)` per side (min 16px), clipped to the frame.
  - degenerate crops (< 8px a side) fall back to the full-frame path for that
    ROI.
  - prompt box = original ROI mapped into upscaled-crop coordinates; center /
    center+negative point variants computed in crop space (same geometry rules
    as today).
  - encode: `set_image_batch(crops)` + per-kind `predict_batch` when the
    predictor supports it, else sequential `set_image` + `predict` (fake
    predictors in tests use the sequential path unless they opt in). In the
    batched negative-point call, a crop whose prompt box is too small for
    negatives (< 6px a side in crop space — rare after ×4 zoom) reuses its
    center-only prompt; the duplicate result dedupes away.
  - postprocess per candidate: zero outside the prompt box (crop space),
    largest component (crop space), then:
    - `segmentation_hires` = crop-space bool mask (kept for matching),
    - `segmentation` = frame-space bool mask (INTER_AREA downscale of the
      component, >0.5 occupancy, pasted at the crop offset),
    - `bbox`/`area` in **frame space** (keeps `MIN_AREA`/`MAX_FRAC` semantics),
    - dedupe in frame space exactly as today.
  - mask dict gains `segmentation_hires` and `zoom = {crop: [x0,y0,x1,y1],
    scale: [sx, sy]}`; all existing keys keep their meaning.

### `pipeline.py` (small change)

- `sam_segments` matches on `m.get("segmentation_hires", m["segmentation"])`
  for both the bank query and `point_matcher.match`. Everything spatial
  (area gate, bbox, polygon, suppression) keeps using the frame-space mask.

### Entry points

- `server.py` and `track_video.py` build the segmenter with zoom enabled.
- `track_video.py` now constructs a `PointMatcher` like the server does
  (closes the CLI/server rescue gap).

## Invariants preserved

- HDC encoder constants and `bank.npz` untouched; silhouettes still normalize
  to the same 64×64 canon — they just arrive with smoother boundaries.
- Matching stays shape-only.
- No YOLO / SAM1 / full-frame automatic masks.
- Mask-dict schema extended, never mutated; consumers without zoom awareness
  keep working.

## Expected quality effects (to validate, not assume)

- Higher effective resolution at SAM2's encoder → better boundaries for small
  targets, fewer no-mask failures.
- Smoother 64×64 silhouettes → HDC scores closer to the rendered-bank
  distribution (scores expected to rise for true targets; watch the REJECT
  band for junk inflation — the sky-junk failure mode is documented).
- Point match inherits cleaner contours (96-point resampling less aliased).

## Validation

1. Unit: upscaler scale/cap/identity; coordinate round-trip (mask placed in
   crop space must land at the exact frame offset/scale); hires-preferred
   matching in `sam_segments`; env-flag fallbacks.
2. Full suite must stay green; the `upscaler=None` path must remain
   byte-identical (existing equivalence harness).
3. A/B on shahed-136.mp4: zoom on vs off — HDC score distributions per
   verdict band, segments accepted, track confirmations.
4. A/B on Det-Fly control set before enabling Real-ESRGAN or changing
   thresholds.

## Out of scope

- Threshold recalibration (only after A/B evidence).
- Real-ESRGAN weights shipping/download automation.
- MPS fp16 autocast default (separate, already flag-gated).
