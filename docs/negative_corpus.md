# Shahed-136 negative evaluation corpus

This corpus answers one narrow question: **does a good segmentation mask belong
to a Shahed-136, or is it a lookalike?** Negatives are evaluation data only.
They never enter the positive memory bank.

## Clean structure

- `src/hdc_det/eval_corpus.py` contains reusable validation, ingestion, freeze,
  and verification logic.
- `tools/eval_corpus.py` is the small command-line entry point.
- `data/evaluation/sources.csv` records each original asset, its exact SHA-256,
  origin, license note, and leakage group.
- `data/evaluation/shahed136_negatives_v1_policy.csv` is the explicit review and
  include/exclude decision for every input clip.
- `footage/negative_corpus_staging/` contains model-propagated candidates.
- `footage/negative_manual_staging/` contains manually imported candidates.
- `footage/eval_corpus_shahed136_negatives_v1/` is the immutable v1 freeze.
- `footage/eval_corpus_shahed136_open_v2/` is the separate v2 freeze adding
  four reviewed open fixed-wing airplane masks; v1 was not edited.
- `footage/evaluation_reports/shahed136_negatives_v1/` contains bank scores and
  per-query reports; reports are kept outside the freeze.

`tools/build_bank.py` and `tools/eval_bank.py` are also thin command-line
wrappers now. Their reusable implementations live in
`src/hdc_det/bank_builder.py` and `src/hdc_det/bank_evaluator.py`.

## Safety contract

1. Every source asset must exist and match its registered SHA-256.
2. Every candidate must point back to its source and leakage group.
3. A complete policy must explicitly include or exclude every input clip.
4. Included samples require an accepted review record.
5. One source group cannot span train/dev/test splits.
6. Selection is deterministic, exact-mask deduped, and capped evenly per
   source group. Bank scores are never used to choose samples.
7. A freeze refuses overwrite and binds its manifests, source registry,
   policy, mask set, and counts with hashes.

The current implementation keeps source videos outside the freeze and stores
their absolute paths in the frozen `sources.csv`. Verification therefore
requires the source vault to remain at the same location.

The Halmstad ingestion additionally verifies a pinned 39-file acquisition
manifest (18 videos, 18 labels, README, LICENSE, and workbook) before decoding.
Its staging publisher refuses any destination at or below a frozen-corpus
marker and publishes through a rollback-safe temporary tree.

## Current v1 contents

The freeze contains 103 good or diagnostic masks across 10 independent source
groups:

- 54 Shahed-136 positives.
- 49 confusers: 12 eagle, 12 helicopter, 1 Shahed-238, and 24 synthetic
  wrong-airframe controls.
- The `vid136` clip is explicitly excluded because that source group appears
  in the train-enriched bank.
- The two downloaded flock clips are registered but not frozen yet. Each bird
  must be segmented as its own instance; a whole flock must not be treated as
  one silhouette.

## Open-v2 contents

The open-v2 freeze contains 107 masks across 12 source groups: the unchanged
103 v1 examples plus four reviewed Halmstad fixed-wing airplanes (one thermal
and three visible). The three clips lacking independent recording provenance
are conservatively one source group. All four score below `0.50` for the live,
clean, and train-enriched banks; they broaden coverage but are not the hard
lookalikes driving current false positives.

## Commands

Validate the source vault:

```bash
.venv/bin/python tools/eval_corpus.py sources-validate \
  --sources data/evaluation/sources.csv
```

Freeze reviewed inputs:

```bash
.venv/bin/python tools/eval_corpus.py freeze \
  --sources data/evaluation/sources.csv \
  --corpus footage/eval_corpus \
  --corpus footage/negative_corpus_staging \
  --corpus footage/negative_manual_staging \
  --clip-policy data/evaluation/shahed136_negatives_v1_policy.csv \
  --out footage/eval_corpus_shahed136_negatives_v1 \
  --freeze-id shahed136_negatives_v1 \
  --max-per-source-group 12
```

Verify before every benchmark run:

```bash
.venv/bin/python tools/eval_corpus.py verify \
  --corpus footage/eval_corpus_shahed136_negatives_v1
```

Verify the expanded open-v2 corpus:

```bash
.venv/bin/python tools/eval_corpus.py verify \
  --corpus footage/eval_corpus_shahed136_open_v2
```

Evaluate only masks that meet the quality gate:

```bash
.venv/bin/python tools/eval_bank.py \
  --bank data/bank_shahed136_train_enriched.npz \
  --bank-manifest data/bank_shahed136_train_enriched.manifest.csv \
  --corpus footage/eval_corpus_shahed136_negatives_v1 \
  --qualified-only \
  --output footage/evaluation_reports/shahed136_negatives_v1/train_enriched_qualified.json \
  --queries-output footage/evaluation_reports/shahed136_negatives_v1/train_enriched_qualified.queries.csv
```

The evaluator reports source-group macro metrics and separate negative slices
for `negative_kind`, `object_class`, and `junk_type`. This keeps easy classes
from hiding a hard failure class.

## Initial result

For quality-qualified masks at the loose 0.50 threshold:

| bank | AUC | recall | false-positive rate | Shahed-238 score |
|---|---:|---:|---:|---:|
| current live `data/bank.npz` | 0.797 | 70% | 22.4% | 1.000 |
| clean exact-cosine candidate | 0.809 | 58% | 16.3% | 0.471 |
| train-enriched exact-cosine candidate | **0.825** | 68% | 18.4% | 0.471 |

The train-enriched candidate gives the best separation. It reduces the live
bank's false-positive rate by about four percentage points while losing two
recall points. It has not been promoted to `data/bank.npz`.

- Real eagle: 0/12 false positives; candidate maximum score 0.467.
- Real helicopter: 0/12 false positives; candidate maximum score 0.265.
- Shahed-238: the candidate correctly rejects it at 0.471.
- All 9 candidate false positives came from the two synthetic wrong-airframe
  controls.

The current live bank still contains the Shahed-238 silhouette as a positive
memory, so it returns a near-perfect 1.000 strict match for the wrong drone.
That is a known class-contamination defect; the clean and train-enriched
candidates remove it.

This is a starting benchmark, not a generalization claim. There are only three
real negative source groups so far. The next collection pass should target real
fixed-wing and delta-wing lookalikes, then segmentation-junk masks as a
separate stress slice.
