# Demo v1 — Live-Presentation Example Gallery

**Date:** 2026-06-12
**Status:** Approved (brainstorming session)

## Purpose

An initial demo of the working SAM → HDC detection pipeline, to be driven live
in a presentation. The demo shows detection on composited scenes built from the
training renders — no real footage claims. It must be reliable on stage:
every example is pre-built and pre-verified; the presenter only clicks an
example and hits Detect.

## Scope

Two deliverables:

1. `make_demo_scenes.py` — offline scene generator producing `demo_scenes/`.
2. A `gr.Examples` gallery added to the existing `app.py`.

Out of scope for v1: video/webcam input, real-world footage, the structural
alignment overlay (pipeline stage 3), pose readout display, any change to
`hdc.py`, `detect.py`, the encoder, or the bank.

## Component 1: `make_demo_scenes.py`

A standalone script (run with `uv run python make_demo_scenes.py`) that
composites rendered drone views onto generated backgrounds and writes
`demo_scenes/<scene-name>.png` plus `demo_scenes/scenes.json` (per-scene
metadata: caption, recommended slider values, expected verdict band).

### Backgrounds — procedural with real-photo escape hatch

Backgrounds are generated procedurally (no licensing, fully reproducible):

- **clear** — blue vertical gradient with faint soft noise.
- **overcast** — gray gradient + low-frequency blurred noise (the
  `test_frame.png` style).
- **fog** — overcast base with heavy blur, lifted blacks, reduced contrast;
  fog strength is a parameter.

Optional `--backgrounds <dir>`: if given, scenes may use real photos from that
directory instead of procedural skies. Not required for v1 output.

### Compositing

- Drone views are picked from `renders/` by pose, looked up via
  `renders/manifest.csv`.
- Pasted via the render's alpha channel, scaled to a target apparent size
  (~15–120 px wingspan depending on scene), with slight Gaussian blur and a
  luminance/tint adjustment toward the background so edges blend.
- In fog scenes, the drone is blended with reduced contrast consistent with
  the background fog level.
- Bird distractors are drawn procedurally (small dark "m"/arc shapes of a few
  pixels, like `test_frame.png`), not from any photo.

### Scene roster (~8 scenes)

| Scene | Contents | Expected result |
|---|---|---|
| `clear_strict` | clear sky, mid-size drone (~80 px) | strict match |
| `clear_birds` | clear sky, drone + 3–5 birds | strict match, birds reject |
| `overcast_birds` | overcast, drone + birds | strict match, birds reject |
| `fog_loose` | fog, mid-size drone | loose band (track & re-query) |
| `tiny_target` | overcast, ~15 px drone | loose band (range floor) |
| `birds_only` | overcast, birds, no drone | all reject — no false alarm |
| `two_drones` | clear, two drones, different poses | both ≥ loose, ≥1 strict |
| `hard_pose` | clear, near-edge-on pose | loose band |

### Self-verification (hard requirement)

After writing each scene, the script runs the actual runtime path on it
(SAM with that scene's recommended thresholds → `normalize_mask` →
`bank.npz` query) and asserts the expected verdict band from the roster table:
drone segments land in the expected band, distractor/background segments
reject. A scene that fails verification is reported and the script exits
non-zero — it never silently ships an unverified example. Pose, scale, or fog
parameters are then adjusted by hand and the script re-run.

`scenes.json` records, per scene: filename, caption (one sentence of
presenter-facing story), recommended `pred_iou`/`stability`/`strict`/`loose`
slider values, expected band, and the verified score(s) from the
self-verification run.

## Component 2: gallery in `app.py`

- Add `gr.Examples` (or a gallery + click handler) listing the scenes from
  `demo_scenes/scenes.json` with captions.
- Selecting an example loads the image **and** sets the sliders to that
  scene's recommended values — e.g. the fog scene pre-sets the lenient SAM
  thresholds, directly demonstrating the "environment policy" knob.
- If `demo_scenes/` is missing, the app runs exactly as today (gallery simply
  absent); no other behavior changes. Detection code is untouched.

## Invariants (from project CLAUDE.md — unchanged)

- Shape only: compositing affects the *input image*; the representation is
  still the SAM segment silhouette. No color/texture/background enters the
  encoder.
- One encoder, one bank (`bank.npz`); `SEED`, γ, D, thresholds untouched.
- `normalize_mask` shared path untouched.

## Error handling

- Scene generator: fail loudly (non-zero exit, named scene) on any
  verification miss; never overwrite a previously verified scene with an
  unverified one.
- App: missing `scenes.json` or scene files → gallery omitted, app still runs.

## Testing

- The scene generator's built-in verification **is** the test: a full
  end-to-end run of the production path on every shipped example.
- Manual check: launch `app.py`, click each example, confirm annotated output
  matches the caption's story.
