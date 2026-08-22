# Commons held-out positive evaluation tranche v1

This is a strictly **evaluation-only diagnostic tranche**. It is not a frozen
benchmark, a source manifest, or bank content. Every row records
`bank_inclusion_authorized=false`, and neither event group may be copied into a
memory-bank/source manifest.

## Strict review result

No clean held-out mask could be justified without inventing hidden boundaries.
All four queries therefore remain diagnostic:

| Source group | Files | Group role | Reason |
|---|---:|---|---|
| `commons_event_irgc_kermanshah_sky_of_power_2023` | 2 | `diagnostic_only` | The 018 view merges cradle pixels into the tail/lower wing in every SAM alternative; the exposed engine and support contact also make the rear outline ambiguous. The cleaner 033 view was not split away from its event. |
| `commons_event_npu_russian_drone_found_2024_01_26` | 2 | `diagnostic_only` | The 01 view contains a blurred region protruding through the airframe boundary and only moderate identity evidence; the 05 airframe is physically damaged with open cavities, separated engine material, torn edges, and snow/debris contact. |

The two groups were kept indivisible. There are zero clean accepted queries,
four diagnostic queries, and zero automatically accepted masks. Diagnostic
scores below are evidence about behavior under imperfect masks, not a clean
recall measurement.

## Fixed-artifact comparison

No score threshold or descriptor parameter was selected or changed. Each mask
was described using the artifacts' already-fixed fill-only configuration and
scored by max cosine over the fixed memories.

| Held-out source group | Baseline mean | Qom candidate mean | Delta | Winner changes |
|---|---:|---:|---:|---:|
| Kermanshah display event | 0.827732 | 0.827732 | 0.000000 | 0/2 |
| NPU recovery event | 0.772246 | 0.772246 | 0.000000 | 0/2 |

Per query, every candidate-minus-baseline delta is exactly `0.0`. The three
added Qom memories never win. Their best score trails the existing render-bank
winner by 0.1924 to 0.3018 across these queries. This small open tranche
therefore provides no evidence that the three Qom display memories generalize
to either independent held-out group.

The exact fixed inputs remained unchanged:

- Baseline `fill_v2_registry13_baseline.npz`: SHA-256
  `ae40b6f0192ec27a1877fba92ad5770414b182fd00905d87747dae48deb5c578`
- Qom candidate `fill_v2_commons_qom_display_ablation.npz`: SHA-256
  `5dbe288b03eb01a318a3f1771eb7c5d6f73de3458fb9fc0e269475732ea6d861`
- Live `data/bank.npz`: SHA-256
  `f75cc80388654339faa1cd81d89d1acae7ad4fd7af52187ac94db63ccd322ab5`

The source-group leakage check passed: the Qom memory group does not overlap
Kermanshah or the NPU event. The frozen evaluation corpus was not accessed.

## Artifacts

- `manifest.csv`: source, mask, prompt, model, review, and group-role bindings
- `run.json`: cache-only model and artifact hashes
- `contact_sheet.png`: final original-resolution visual review aid
- `fixed_artifact_eval/queries.csv`: exact per-query scores and winners
- `fixed_artifact_eval/report.json`: per-group summary and fixed-input hashes

Selected masks use cached `facebook/sam2.1-hiera-small` revision
`ee5bba1d82bb8749febdf90f45e84b687142ba03`, fixed alternative index 1,
followed only by largest-8-connected-component cleanup. No smoothing, hole
fill, morphology, or manual contour drawing was used.

## Reproduce segmentation

```bash
HF_HUB_OFFLINE=1 .venv/bin/python tools/stage_commons_positive_masks.py \
  --mode heldout_eval \
  --source-root data/open_assets/staging/positives/commons \
  --provenance data/open_assets/staging/positives/commons/provenance.csv \
  --prompts data/open_assets/staging/positives/commons/heldout_segmentation_prompts_v1.json \
  --reviews data/open_assets/staging/positives/commons/heldout_segmentation_reviews_v1.csv \
  --out data/open_assets/staging/positives/commons/derived_heldout_eval_masks_v1 \
  --model facebook/sam2.1-hiera-small \
  --device cpu \
  --overwrite
```

## Reproduce fixed comparison

The evaluator refuses to overwrite existing outputs, so direct reproduction
must use new output filenames or first move the existing report aside.

```bash
.venv/bin/python tools/eval_commons_heldout_masks.py \
  --segmentation-root data/open_assets/staging/positives/commons/derived_heldout_eval_masks_v1 \
  --baseline data/open_assets/experiments/fill_v2_registry13_baseline.npz \
  --candidate data/open_assets/experiments/fill_v2_commons_qom_display_ablation.npz \
  --report-out /tmp/commons-heldout-report.json \
  --queries-out /tmp/commons-heldout-queries.csv
```

Safety/summary tests:

```bash
.venv/bin/python -m pytest -q \
  tests/test_positive_staging.py tests/test_heldout_positive_eval.py
```

Expected result: `19 passed`.
