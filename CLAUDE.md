# CLAUDE.md

This file provides guidance to Claude Code when working with this repository.

## Current Runtime

The live application is now a single motion-guided SAM2 path with ROI
super-resolution:

`video frames -> motion ROI tracker -> context crop + upscale (roi_zoom.py) -> SAM2 box/point prompts on the crop -> HDC silhouette matching on the hi-res silhouette -> point-match verify -> temporal tracking`

There is no YOLO runtime path and no SAM1/full-frame automatic-mask endpoint.

Important files:

- `server.py` — FastAPI backend at `http://127.0.0.1:7799`; exposes `/api/state` and `/api/video/jobs`.
- `console/Drone Detection Console.dc.html` — current browser UI; video jobs only plus memory-bank view.
- `motion.py` — signal-processing ROI proposal and temporal ROI tracking.
- `sam2_guided.py` — SAM2 image-predictor adapter; accepts motion ROIs, crop-zooms each one when an upscaler is set, and returns mask dictionaries (plus `segmentation_hires`/`zoom` on the zoom path).
- `roi_zoom.py` — pluggable ROI upscalers (Lanczos default; `HDC_SR_BACKEND=realesrgan` optional).
- `pipeline.py` — shared SAM2-only temporal loop; it calls `generate_from_rois` and never falls back to full-frame segmentation.
- `track_video.py` — CLI for the same motion-guided SAM2 video path.
- `hdc.py`, `bank.npz` — silhouette normalization, RFF encoder, and Shahed-136 memory bank.
- `temporal.py` — VSA track manager and tentative-to-confirmed lifecycle.

## Commands

```bash
uv run python server.py
uv run python track_video.py --video live_shahed-136.mp4 --fps 6 --max-long-side 1024
uv run python -m pytest
uv run python pack_runtime.py   # build HDC_Det_runtime_<date>.zip (runtime-only distro)
```

Never hand-roll the runtime zip: `pack_runtime.py` computes the python file
set from the import graph (a hand-rolled 2026-07-01 zip shipped without
`roi_zoom.py` and crashed on the first video job).

SAM2 loading is handled by `sam2_guided.py`. Configure either local SAM2 files with
`HDC_SAM2_CHECKPOINT` and `HDC_SAM2_MODEL_CFG`, or use `HDC_SAM2_HF_MODEL`
(default: `facebook/sam2.1-hiera-tiny`) if the installed SAM2 package supports
`SAM2ImagePredictor.from_pretrained`.

Runtime env flags: `HDC_SAM2_ZOOM=0` disables the crop-zoom SR path;
`HDC_SR_BACKEND` picks the upscaler (`lanczos` default, `realesrgan` optional);
`HDC_SAM2_MPS_AUTOCAST=fp16` opts into fp16 autocast on MPS (unvalidated —
A/B before trusting verdicts).

## Design Invariants

- SAM2 is a promptable mask extractor, not the detector.
- Motion/saliency proposes small candidate ROIs before SAM2 runs.
- HDC bank matching makes the shape decision from normalized silhouettes.
- Matching remains shape-only: no color, texture, or background features in the bank.
- Keep the bank encoder constants in `hdc.py` stable unless rebuilding `bank.npz`.
- Avoid reintroducing YOLO, SAM1, `/api/detect`, or `/api/track/*` runtime paths.
