# Motion-Seed Ablation — can motion alone produce SAM2's seed box?

2026-07-12. Question: the leaned runtime (SAM2 video predictor + HDC bank) needs ONE
seed box; can a motion-only front-end produce it automatically?

## Setup
- GT frozen from the three validated 100%-pickup seeded runs (`gt/*.json`):
  per-frame SAM2 boxes + the seed each run used.
- Three proposers built BLIND (no access to footage/runs/, no git archaeology of the
  deleted motion.py, ONE param set across all clips):
  - `framediff` — 3-frame differencing + morphology + blobs
  - `bgsub`     — MOG2 pre-warm + freeze + blobs
  - `camcomp`   — LK-flow + RANSAC homography camera compensation, warp, 3-frame diff
  (code + debug overlays in the session scratchpad `motion_ablation/`)
- Eval = rank-1 proposal seeds `scripts/vp_probe.py --hdc` (bank v2.2,
  thresholds 0.70/0.50); compared to the GT-seeded reference. Runs in `eval/`.

## Final table (rank-1 proposal, per clip)

| seed source | shahed_136 (static cam, tiny target) | gta_042 (follow cam, heavy near-field parallax) | gta_106 (follow cam, locked on target) |
|---|---|---|---|
| GT reference | 100% pickup, 8S/54L/4R (v1 bank) | 100%, 14L/27R | 100%, 10L/31R |
| framediff | IoU 0.09 (nose sliver) → 98.4% pickup, **0S/11L/49R**, max 0.56 — PARTIAL | IoU 0.0 → 2.9% pickup, 1R — FAIL (safety held) | IoU 0.0 → 9.8% pickup, 4R — FAIL (safety held) |
| bgsub | IoU 0.09 (dark-core sliver) → 98.4% pickup, **0S/16L/47R**, max 0.59 — PARTIAL | IoU 0.0 → 12.9% pickup, 2L/2R — FAIL (**2 loose FPs**, max 0.551) | IoU 0.12 (side clip) → 57.1% pickup but ALL TERRAIN (mask leaked off the partial box, drifted off-frame; **3 loose FPs**, max 0.584) — FAIL |
| **camcomp** | **IoU 0.71 → 100% pickup, 61S/2L/1R, max 0.97 — PASS** | IoU 0.0 → 5.4% pickup, 1L/1R — FAIL (**1 loose FP**, 0.518) | **IoU 0.76 → 100% pickup, 1S/14L/20R — PASS** (first propagated bbox within 1px of GT) |

S/L/R = MATCH_STRICT / MATCH_LOOSE / REJECT.

## Findings

1. **Motion CAN produce the seed — but only camera-compensated motion.** camcomp
   passed 2/3 clips with tracks matching or exceeding the GT-seeded reference.
   Plain differencing and bg-subtraction structurally invert on follow cameras
   (target = least-moving thing in frame).
2. **Seed extent drives identification; seed location only drives tracking.**
   Same clip, same pipeline: 12–16px partial boxes → ~98% pickup but 0 STRICT
   (fragment silhouettes); full-extent box → 61 STRICT, max 0.97. Any motion
   seeder must dilate its blob to full object extent before seeding.
3. **Wrong seeds die fast and quietly.** Zero-overlap seeds collapsed propagation
   in 1–3 frames (pickup 3–13%); the drone was never captured. Failure mode is
   silence, not a sustained false track.
4. **Loose-band leak scales with junk blob size**: 116px→0.366, 929px→0.518,
   ~2,300px→0.551 (plus 3 terrain FPs at ≤0.584 from the leaked gta_106 bgsub
   track). All 6 observed false positives sit BELOW 0.60; STRICT never
   false-fired on any junk in any run →
   **HDC_LOOSE=0.60 for auto-seeded/cluttered regimes** suppresses every breach
   observed here (confirms the CLAUDE.md threshold note with data).
   Corollary from the same run: a PARTIAL-overlap seed is worse than a
   zero-overlap seed — zero-overlap dies silently in 1-3 frames, while partial
   overlap lets the mask leak into background and produce a long junk track.
5. **Open case: heavy near-field parallax (gta_042) defeats all motion-only
   approaches.** camcomp detected the drone internally but couldn't outrank
   off-plane terrain lookalikes without an appearance cue. Natural completion:
   query top-K motion candidates against the HDC bank and seed the best match —
   keeps the bank as sole decision-maker.
