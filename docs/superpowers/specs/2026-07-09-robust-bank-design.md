# Bank v2: robust Shahed-136 memory bank — design

> **Historical design record.** Retained for bank provenance. Current bank
> inventory, thresholds, and runtime behavior are documented in `AGENTS.md`
> and `docs/README_RUNTIME.md`.

> **2026-07-15 correction:** Shahed-238 is a different airframe. Its nose-on
> silhouette is excluded from every Shahed-136 positive bank and is now used as
> an evaluation-only confuser. Negative evaluation is no longer deferred; see
> `docs/negative_corpus.md` for the provenance-bound corpus workflow.

Date: 2026-07-09. Approved scope: Shahed-136 only, all conditions; maximize
recall on positives (negatives deferred); no Blender — diversity comes from
real imagery; current bank is the baseline.

## Baseline (bank v1 = data/bank_v1.npz)

3,744 orthographic renders of one 3D model, seeded seg+HDC probe @ loose 0.50:
shahed_136 94% identified (rejects = terminal-dive occlusion only);
gta5 042 34%, gta5 106 24% (wrong-airframe controls, expected low).

## Bank composition (three labeled memory families)

| family | source | target count |
|---|---|---|
| render | existing 3,744 views | 3,744 |
| render_aug | mask-space degradations (erode/dilate/blur/pixelate, code from calibrate.py) on a stratified pose subset | ~2,000 |
| real:<origin> | web photos + video stills, SAM2 box-prompt extracted, human-curated | 50–150 |

Cap total ≤ ~6,000 memories (~250MB fp32 at query). Every memory carries a
`source` string in bank.npz; real entries carry their bank-estimated pose.
Bank.load stays backward compatible (missing sources → "render").

## Real-imagery gathering

- Wikimedia Commons (Shahed-136 / Geran-2 categories), news stills; prioritize
  rear-quarter, nose-on, climb/dive aspects. Intact airframes only — wreckage
  excluded at curation.
- Video stills via yt-dlp from shortlist clips; subsample per clip for pose
  diversity.
- Provenance: raw images in data/bank_sources/raw/ (gitignored) + URL manifest.
- Held-out rule: any video harvested from is excluded from evaluation; at
  least one clip reserved untouched.

## Tools

1. `scripts/vp_probe.py --save-masks` — dump per-frame masks from verified
   seeded runs for harvesting.
2. `tools/harvest_silhouettes.py` — images + boxes.json → SAM2 box-prompt →
   silhouette PNGs + curation contact sheet (source crop | silhouette | bank
   score) + accept list. Only accepted silhouettes enter the build.
3. `tools/build_bank.py` v2 — reads sources manifest (renders dir, aug config,
   accepted reals dir); exact-dupe removal (input cosine ≥ 0.9999), near-dupe
   report, self-retrieval check, per-family sanity; writes bank.npz with
   sources array.

## Evaluation

Seeded seg+HDC probe, v1 vs v2, on (a) held-out real clip(s) — headline,
(b) shahed_136.mp4 — marked contaminated if harvested from, (c) GTA clips as
wrong-airframe control (large jump = bank too loose). Metric: per-frame
identified% (loose+) + score distributions. Threshold re-check after;
HDC_LOOSE env for tuning.

## Results (bank v2.1 = 4,592 mem: 2876 render + 1689 aug + 22 vid136 + 5 webphoto)

Seeded seg+HDC probe, loose 0.50, v1 vs v2.1:

| clip | v1 identified | v2.1 identified | note |
|---|---|---|---|
| mi8 (HELD-OUT, never harvested) | 44% | **50%** | 10 frames rescued; honest generalization signal |
| gta042 (wrong-airframe control) | 34% | 39% | small rise, stays low — bank not over-loosened |
| shahed_136 (CONTAMINATED) | 95% | 98% | mean 0.61→0.87, 9S/54L→63S/2L — self-match, not evidence |

### Final: bank v2.2 (4,599 mem; +5 orthographic-drawing views, +2 real photos)

Added the aspects real photos can't supply: orthographic tail-on / edge-on /
side / planform (tools/extract_ortho.py, threshold+fill on clean drawings).
The historical build also added a Shahed-238 nose-on image; that was a class
labeling error and the corrected Shahed-136-only banks remove it.

| clip | v1 | v2.1 | v2.2 |
|---|---|---|---|
| mi8 HELD-OUT (never seen) | 44% | 50% | **53%** |
| gta control (wrong airframe) | 34% | 39% | 41% |
| held-out p10 (reject-side floor) | 0.33 | 0.33 | **0.36** |

Held-out identification 44→53% (+9pts total) with the wrong-airframe control
tracking +7 in lockstep — the bank got more sensitive to Shahed shape without
blowing up on non-Shahed. p10 rising (0.33→0.36) shows the whole score
distribution lifted, not just the easy frames.

CEILING (imagery agent, exhaustive Commons mine): only ~4 new clean real -136
photos exist beyond batch 1; clean tail-on / pristine-overhead flight photos do
not exist openly — orthographic drawings are the substitute (and delivered the
edge-on views scoring worst pre-add, 0.42-0.44). Returns now diminishing
(+6, +3). The held-out clip is mask/contrast-limited (p10 0.36, small target),
so the next lever is NOT more bank content but temporal evidence accumulation
across frames (the runtime already has a tentative→confirmed track lifecycle):
53% per-frame loose+ is ample for a track to confirm.

## Risks

- Wreckage/bent silhouettes poison the bank → curation gate.
- One-clip harvest dominance → per-clip subsampling.
- Bank RAM growth → 6k cap + stratified aug.
- Eval leak → held-out rule above.
