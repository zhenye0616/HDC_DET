# Top-K auto-seed selection — three-real-clip ablation

Run date: 2026-07-21
Runtime under test: camera-compensated motion proposals → SAM2.1 Hiera Tiny →
live 1,968-view HDC bank, including the shipped tiny-target refinement.

## Question

Can the system choose the correct SAM track automatically when the motion
rank-1 proposal is wrong?

The live server currently accepts up to three proposals from
`hdc_det.seedbox.propose_seed_box` but unconditionally uses proposal 1.  This
ablation runs real SAM2 propagation for every proposal, selects one track from
HDC evidence alone, and only then reveals frozen target masks for evaluation.

## Clips

All three inputs are real videos from `footage/clips/real/`:

| clip | scene | reason included |
|---|---|---|
| `roadside_det` | tiny target, cluttered foreground | demonstrated rank-1 failure |
| `alarabiya_dhiqar` | operational footage, sky target | second independent rank-1 challenge |
| `shahed136_nbc` | flagship moving Shahed clip | preserves a known rank-1 success |

`shahed136_nbc` is marked `suspect: true` in the frozen corpus because its
source group overlaps bank-development material. It is valid for checking
automatic seed selection on the demo clip, but not as independent recognition
generality evidence.

## Frozen protocol

The selector was fixed before the SAM runs:

1. Run the current camera-compensated motion proposer and retain its top three
   candidates.
2. Seed the real SAM2 video predictor with each candidate and propagate to the
   end of the clip.
3. Score every usable SAM mask with the live HDC bank. Tiny masks pass through
   the shipped guarded refinement path.
4. Rank candidate tracks lexicographically by:
   - highest sustained four-of-seven HDC support floor;
   - STRICT-frame rate (`score >= 0.70`);
   - safe-hit rate (`score >= 0.60`);
   - p90 score, median score, mask coverage, motion confidence.
5. Select the highest-ranked candidate without using target masks.
6. Compare the selected raw SAM masks with the frozen manual-seed SAM target
   masks.

Primary success criterion: the selected track must have mask IoU `>= 0.10` on
at least 80% of comparable target frames and median mask IoU `>= 0.30`.

## Result

**PASS: rank-1 motion selected the target on 1/3 clips; top-K SAM/HDC
selection selected the target on 3/3 clips.**

| clip | motion rank 1 correct? | selected rank | 4-of-7 support | target pickup | median target-mask IoU | final |
|---|---:|---:|---:|---:|---:|---|
| roadside | no | **3** | **0.704** | **100%** | **0.868** | PASS |
| Al Arabiya | no | **3** | **0.592** | **100%** | **0.965** | PASS |
| NBC Shahed-136 | yes | **1** | **0.891** | **100%** | **0.964** | PASS |

### Candidate detail

| clip / rank | motion confidence | 4-of-7 support | STRICT | safe hits | target pickup | correct target? |
|---|---:|---:|---:|---:|---:|---|
| roadside 1 | 0.512 | 0.487 | 0 | 2 | 0% | no |
| roadside 2 | 0.256 | none | 0 | 0 | 0% | no |
| **roadside 3** | 0.194 | **0.704** | **6** | **19** | **100%** | **yes** |
| Al Arabiya 1 | 0.662 | 0.358 | 0 | 0 | 0% | no |
| Al Arabiya 2 | 0.530 | 0.317 | 0 | 0 | 0% | no |
| **Al Arabiya 3** | 0.442 | **0.592** | 0 | **2** | **100%** | **yes** |
| **NBC 1** | 0.970 | **0.891** | 62 | 63 | **100%** | **yes** |
| NBC 2 | 0.477 | 0.880 | 67 | 68 | **100%** | yes |
| NBC 3 | 0.463 | none | 0 | 0 | 0% | no |

The key result is not merely that an oracle candidate existed. On both clips
where rank 1 was wrong, the frozen HDC selector chose the same candidate that
the hidden target-mask evaluation identified as correct.

Al Arabiya's winning support floor is 0.592, below the conservative 0.60
auto-seeded identification floor. That does not invalidate seed selection:
the selector correctly chooses which object SAM should follow, while the
separate identification/video rule remains free to abstain. It does mean the
selection score must not be presented as a confirmed identity.

## Visual evidence

The videos in `overlays/` contain one file per clip/candidate:

- orange contour: candidate SAM track;
- green contour: frozen target mask when available;
- cyan box: original motion proposal;
- header: HDC score and target IoU.

For roadside, candidate 1 tracks the lower-left foreground structure while
the green target remains in the sky. Candidate 3's orange contour lies on the
green target throughout the comparable frames.

## Interpretation

The proposed architectural completion works on this three-real-clip set:
motion is useful for proposing locations but should not be trusted to choose
the target alone. SAM propagation plus temporal HDC evidence contains enough
signal to re-rank the candidates correctly, including the exact roadside
failure shown in the console.

This run evaluates candidate tracks to the end of each clip. It took roughly
97 seconds for roadside, 50 seconds for Al Arabiya, and 161 seconds for NBC
across all three candidates. Therefore the result validates selection quality,
not production latency. Before wiring it into the server, the next ablation
should freeze a short-preview policy (for example 7–12 propagated frames per
candidate), add no-drone negative clips, and require the same 3/3 target
selection with safe abstention on negatives.

## Artifacts

- `run_ablation.py` — reproducible runner and frozen selector
- `results.json` — proposal, SAM/HDC, ground-truth, and per-frame results
- `overlays/*.mp4` — nine visual candidate-track audits
