# Open asset workspace

This directory contains reviewed inputs and isolated experiments for the
Shahed-136-only memory-bank program. Nothing here is automatically promoted to
`data/bank.npz`.

## Ledgers

- `assets.csv`: strict asset identity, license, SHA-256, class, source-group,
  lineage, review, and redistributability registry.
- `acquisition_queue.csv`: useful sources that are blocked or still require
  audit. A row here is not approved data.
- `render_sets_v1.csv`: render sweeps accepted or rejected for candidate-bank
  work. Accepted rows must pass the matching `render_config.json` and
  `manifest.csv` validation.
- `positive_sources_open_v1.csv`: five technical-drawing masks used only for
  the recorded drawing ablation. Although its rows use the builder's `bank`
  split vocabulary, this ledger is not approved for live promotion; the
  experiment found no score improvement. Each row is bound to the generic
  reviewed evidence bundle beside the masks (`run.json` + `manifest.csv`).
- `positive_sources_commons_qom_ablation_v1.csv`: three reviewed masks from
  one physical-display event, enabled only for an isolated descriptor
  ablation. `bank_inclusion_authorized=false` for every row; the ablation
  changed no benchmark query score. Each row binds the exact SAM staging run,
  reviewed manifest row, review verdict, and mask SHA-256.

## Directories

- `raw/`: exact downloaded geometry/reference bytes.
- `metadata/`: publisher/API metadata captured for provenance and lineage
  audit.
- `renders/`: pose sweeps and coarse audit renders. Only a render set marked
  accepted in the ledger may be consumed.
- `derived/`: masks derived from registered source assets.
- `staging/`: unreviewed or reviewable open-data candidates. Staging data is
  never benchmark or bank data by itself.
- `experiments/`: non-live banks, descriptors, per-query scores, and reports.

## Safety rules

1. Positives must be confirmed Shahed-136. Shahed-131, Shahed-238, other UAVs,
   and ambiguous wreckage are not positive memories.
2. Negatives remain evaluation/calibration data and never enter a positive
   bank.
3. One event, video, physical display, or derivative family is one indivisible
   `source_group` unless independence is proven.
4. Multiple filenames or uploads do not prove independent mesh lineage.
5. Review status, file hash, and license must be checked from the ledger before
   consuming local bytes.
6. Frozen corpora and the live bank are not modified by staging or ablation
   tools.
7. Every included real/drawing row must say exactly
   `bank_inclusion_authorized=true`; blank values and aliases such as `yes` or
   `1` fail closed. Ablation consumers accept only exact `false` plus
   `intended_use=offline_descriptor_ablation_only`.
8. An ablation row must bind an evidence `run.json`, its `manifest.csv`, one
   accepted review row, and the exact mask SHA-256. The loader verifies the
   complete hash chain, the asset/source group, and the review status before
   reading the mask. SAM staging and deterministic drawing extraction use the
   same generic evidence contract without claiming the same generation method.
9. A real/drawing source row must bind its `asset_id` and `source_group` to an
   accepted exact source byte in `assets.csv` when the registry is supplied.

See `docs/open_source_memory_bank.md` for the measured results and promotion
gate.
