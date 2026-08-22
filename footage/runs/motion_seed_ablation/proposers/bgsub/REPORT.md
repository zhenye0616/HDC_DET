# Background-subtraction seed proposer — ablation report

Blind motion-only seed-box proposer. Classical CV only (cv2 + numpy), no ML.
Up to 3 candidate seed boxes in rows 0..11 (the seeding window). ONE parameter
set for all clips.

## Pipeline
1. Sample per contract: step = round(native_fps/6); keep frames idx%step==0;
   resize long side <= 1024 (INTER_AREA). Coords in this space (1024x576).
2. Pre-warm then freeze: run MOG2 over the whole window span (frames 0..11*step)
   with adaptive learning so a moving target is averaged out of the background;
   then rewind and re-read sampled rows with learningRate=0. Biggest quality
   lever: turns a cloud-drift-saturated mask into a near-empty mask holding
   essentially only the true mover.
3. Clean-up: threshold at 200 (drop MOG2 shadow=127), open(3x3), close(5x5).
4. Blobs: connectedComponentsWithStats; drop area<6px, area>12% frame, aspect>5.
5. Per-blob quality = size preference (log-Gaussian, small-favouring, ~0.2%
   area) x fill x aspect x border penalty x isolation (lone compact mover beats
   a blob buried in a busy foreground field).
6. Trajectory clustering + persistence ranking: chain blobs across rows by
   nearest-MEMBER proximity (70px) so a translating target links row-to-row;
   rank clusters by max(q) + 0.22*min(rows_present-1, 6). A real target persists
   many rows; warm-up/edge artifacts flash for 1-2. Emit top-3 best-first.

## Parameters (single set)
fps 6 / long<=1024; MOG2 history 120 / varThreshold 60 (keep strong-contrast
motion, suppress soft cloud drift); open3 close5; min area 6px / max 12% frame;
max aspect 5; box margin max(4px, 0.2*longside); cluster radius 70 (nearest
member); persistence 0.22 cap 6; isolation radius 130 / scale 1600.

## Per-clip (honest)
- shahed_136 (static cam, tiny target, cloudy sky) — WORKS. Pre-warm+freeze+high
  varThreshold collapses the mask to ~1-2 blobs/row mid-window; drone becomes
  rank-0, often the ONLY foreground, smooth trajectory ~(295,525)->(285,303)
  across rows 5-10. Proposal #0 (row8 [283,344,297,360]) sits on the drone's dark
  core (tight because frozen-motion lights only the dark centre of the delta).
  #1/#2 are transient warm-up blobs (rows 1-2), correctly ranked below.
- gta_shahed_042-049 (FOLLOWING cam, drone vs sky) — FAILS by construction.
  Camera tracks the drone => drone is stationary in-frame and absorbed into the
  background; terrain sweeps by (parallax) and lights up the lower frame. Drone
  NOT detected; all 3 proposals land on the moving horizon/hillside. High
  confidence but meaningless (ranks terrain clutter).
- gta_shahed_106-113 (FOLLOWING cam, drone low over terrain) — LUCKY/FRAGILE.
  Mask saturated with parallax blobs; drone flies against textured terrain so its
  parallax differs enough to be segmented and #0 happens to land near it. NOT
  robust — one of hundreds of near-equal terrain blobs that won by chance.

## Bottom line
Pure background subtraction is a viable seed proposer only when the camera is
static relative to the background: pre-warm to bake the slow background (clouds)
into the model, read the frozen residual, and a small hard-contrast mover pops
out (shahed_136 reliable #0). It fails by construction on following-camera clips
(target is the stable element; background moves), and no single motion-only
parameter set fixes that — it needs camera-motion compensation or an
appearance cue, both out of scope for a bg-sub-only ablation.

## Files
propose.py (CLI: python propose.py --video <path> --out <json> [--debug-dir <dir>]);
<clip>.proposals.json; debug/<clip>/<clip>_row{NN}.png (left: frame+raw blobs
yellow+ranked proposals green; right: cleaned mask).
