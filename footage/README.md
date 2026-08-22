# footage/

Local video inputs plus structured experiment evidence. This directory is not
ignored wholesale: pixel-heavy artifacts stay local, while small reports,
scripts, manifests, configs, and selected run records remain eligible for
review. See [`docs/ARTIFACT_POLICY.md`](../docs/ARTIFACT_POLICY.md).

Gitignored by default:

- source and derived video files;
- decoded `frames/` trees;
- raster `masks/` trees (keep their manifests/labels separately);
- rendered `overlays/` and directories whose name contains `overlay`;
- local `jobs/` payloads.

Not ignored by those rules: `REPORT.md`, `run.json`, `*_run.json`, manifests,
ground-truth JSON/CSV, and experiment scripts. Treat that as eligibility, not
an instruction to stage every result; keep only bounded evidence needed to
review a conclusion.

## clips/ — Local Inputs

| directory | contents |
|---|---|
| `clips/real/` | real drone clips plus the T-72 pier close/drive demo clips |
| `clips/synthetic/` | synthetic/game target and confuser clips |
| `clips/source/` | raw, untrimmed provenance downloads |
| `sources/confusers/` | local source videos used to build negative cases |

Useful manual seed references for older seeded probes (processed coordinates
at long-side 1024):

- `shahed_136.mp4`: `--seed-frame 6 --seed-box 275 390 350 445`
- `mi8_heldout.mp4`: `--seed-box 365 250 450 300`
- `gta_shahed_042-049.mp4`: `--seed-box 345 350 700 470 --max-area 60000`
- `gta_shahed_106-113.mp4`: `--seed-box 370 355 660 445 --max-area 60000`

The live UI accepts a manual seed or its preset-specific auto-seed path; these
boxes are reproducibility notes, not current auto-mode configuration.

## runs/ — Experiment Evidence

Campaigns currently present include:

| directory | purpose |
|---|---|
| `runs/motion_seed_ablation/` | frozen classical drone motion proposer evidence |
| `runs/auto_seed_topk_real3/` | drone top-K SAM/HDC selection evidence |
| `runs/tank_real_pier/` | T-72 bank runs and concise reports |
| `runs/t72_runtime_interpretability_demo*/` | local display-only projection demos |
| `runs/seg_only/`, `runs/seg_hdc/` | seeded segmentation / HDC probes |
| `runs/backbone_ab/`, `runs/bank_ab/` | historical model and bank comparisons |
| `runs/preproc_seg/`, `runs/harvest/` | historical preprocessing and harvest runs |
| `runs/_legacy/` | pre-lean-path artifacts retained only as local reference |

A run may contain a watchable video, decoded frames, and a structured JSON
record. The video and frames are local artifacts; retain a concise JSON record
or report only when it captures the parameters and outcome needed for review.
