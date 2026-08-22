# HDC_Det Runtime Package

The release is split into two archives with the same top-level
`HDC_Det_runtime` directory:

- `HDC_Det_runtime_code_<date>.zip` contains only executable runtime code,
  the browser console, dependency lock, licenses, and Windows launcher.
- `HDC_Det_runtime_banks_<date>.zip` contains both HDC memory banks, their
  locked video rules and manifests, and the rendered memory thumbnails.

The code archive contains no HDC memory data. Extract both archives into the
same parent directory and merge their `HDC_Det_runtime` folders before launch.

The packer generates a compact silhouette for every unique mask referenced by
either shipped bank manifest and preserves its relocatable `data/...` path.
This keeps exact-reference and pose thumbnails available for any winning
memory row without shipping the full-resolution source-mask corpora.

It intentionally excludes local virtual environments, development docs, generated
job outputs, demo videos, screenshots, and model weight/checkpoint files.
On Windows, the launcher downloads model weights into
`%LOCALAPPDATA%\HDC-Det\huggingface`, outside the extracted package, and reuses
that cache on later launches. The OWLv2 checkpoint is pinned to an explicit
revision; SAM2 is selected by model ID and therefore follows the snapshot
resolved by the local Hugging Face cache.

## Run

On Windows, extract the code ZIP and bank ZIP into the same parent directory,
merge the shared `HDC_Det_runtime` folder, and double-click `run_demo.bat`. The
launcher verifies both banks and rules before downloading anything. It then
installs `uv`, Python 3.12, the locked runtime dependencies, and both required
models without administrator access, starts the server, and opens the console.
The first launch needs an internet connection and several gigabytes of free
disk space for PyTorch and model caches; later launches reuse them.

From a full source checkout on macOS/Linux, run manually:

```bash
uv sync --frozen
uv run python -m hdc_det.server
```

Then open:

```text
http://127.0.0.1:7799
```

## Target presets

The upload screen intentionally exposes exactly two target presets:

- **Drone** uses motion proposals, SAM2/HDC seed validation, and the shipped
  Shahed-family bank.
- **Tank** uses a confidence-gated OWLv2 semantic box, SAM2 tracking, and the
  shipped T-72 bank. A low-confidence detector result safely abstains.

A manual box is an override for either preset, not a third target mode. It
bypasses automatic acquisition while keeping the selected preset's bank, rule,
and run provenance.

## Locked video decision

The runtime does not confirm a target from one lucky frame. Each preset binds
its own bank and locked temporal rule when the job enters the queue, so Drone
and Tank jobs cannot accidentally score against each other's memories. Both
shipped rules sample at 6 FPS and require:

- at least five masks are usable;
- each counted mask is at least 16 pixels on its longest side;
- at least 90% of its foreground belongs to the largest component; and
- at least four of seven consecutive observations score at or above the
  preset threshold (0.58 for Drone, 0.68 for Tank).

The rules in `data/video_rule.json` and `data/banks/t72_v1.rule.json` are bound
to the exact SHA-256 of their corresponding bank. The server refuses a
mismatched rule/bank pair and rejects a different requested sampling rate.
Missing or low-quality masks count as misses; they are not deleted from the
temporal window.

## Default Inference Configuration

By default the runtime uses:

```text
HDC_SAM2_HF_MODEL=facebook/sam2.1-hiera-tiny
image_size=1024
mask_memory=3
memory_pe_policy=tail
```

The three-slot setting retains checkpoint temporal-position slots `[4, 5, 6]`.
It is applied after the pretrained checkpoint loads. To return to the native
seven-slot SAM2 memory without changing code, restart the server with:

```bash
export HDC_SAM2_MASK_MEMORY=7
```

These developer-only values are not returned by `/api/state`, job
status/progress responses, or the public final-run header. The internal
`run.json` retains the full runtime provenance for local diagnostics and
reproducibility.

## Projected Barrel-Tip Annotation

Tank frames may include one display-only `barrel_tip` projected from the
audited T-72 render sidecar. This is a pose-template explainer, not an
automatic point detector: it does not find a correspondence in current RGB
pixels, has not passed a real-footage accuracy qualification, and never feeds
the HDC verdict or confirmation latch. The API therefore reports
`qualified: false`, `accuracy_qualified: false`, and
`decision_role: "display_only"` even when a marker is visible.

The runtime fails closed when pose provenance is unavailable, the silhouette
is orientation-ambiguous, the baked tip is invisible/missing, or refined-mask
coordinates cannot be mapped safely. On a raw per-frame HDC `REJECT`, any
visible marker is downgraded to non-affirmative `barrel_like_tip` evidence.
The former all-24 display mode and metadata-free pose fallback have been
removed; the full sidecar remains offline ground-truth/reference inventory.

`HDC_PART_POINTS=0` disables sidecar loading. `HDC_PART_GATE` may override the
default `0.60` ambiguity threshold only with a finite value in `[0, 1]`;
invalid values revert to the default. The successor automatic, no-training
point-lock design is documented in `docs/NEXT_SPRINT_POINT_LOCK.md` and remains
separate from HDC matching.

## Buffered Live Output

During propagation, completed model records enter a bounded CPU render queue.
Raw frames and vector-ready mask metadata are published incrementally through
`/api/video/jobs/{id}/progress`; the browser begins adaptive playback after
three ready frames and stalls at the live edge instead of wrapping. Playback
speed is not locked to a requested FPS.

The server still stages a finite source clip before SAM2 propagation starts.
Manual seeds and an unambiguous single auto-seed candidate publish while SAM2
is running. When auto-seeding produces multiple candidates, the winner must be
selected before its frames can be published without showing the wrong track.

Optional buffering controls are:

```bash
export HDC_DET_PLAYBACK_BUFFER_FRAMES=3
export HDC_DET_FRAME_RENDER_QUEUE_SIZE=4
export HDC_DET_VIDEO_UPLOAD_CHUNK_SIZE=1048576
```

Uploads are persisted in bounded chunks; they are not read into server memory
as one large request body.
