# Commons positive segmentation tranche v1

This is a **review-only staging artifact**, not memory-bank content. No mask in
this directory is authorized for bank inclusion, and no file was copied to
`data/bank_sources`, `data/evaluation`, or either live/frozen bank.

## Reviewed result

| Source | Source group | Decision | Reason |
|---|---|---|---|
| `commons_qom_2023_033` | `commons_event_irgc_qom_sky_of_power_2023` | `staging_pass_display_only` | Complete high-resolution outline; cradle separated |
| `commons_qom_2023_042` | same Qom event | `staging_pass_display_only` | Complete oblique outline; cradle separated |
| `commons_qom_2023_095` | same Qom event | `staging_pass_display_only` | Complete outline; cradle separated; visible interior gap retained |
| `commons_national_aerospace_park_2024_022` | National Aerospace Park physical exhibit | `visual_reject_contamination` | Display fixture remains attached and pedestal obscures part of the boundary |
| `commons_npu_dnipropetrovsk_shahed_2024_01` | Dnipropetrovsk recovery event | `diagnostic_only_occluded` | Branches/reeds cross the outline and a person overlaps the tail |
| `commons_npu_dnipropetrovsk_shahed_2024_02` | same recovery event | `diagnostic_only_occluded` | Vegetation, branch, placard, and technician contaminate or hide the outline |

The three Qom masks are three correlated views from **one source group**, not
three independent real-airframe lineages. They depict a physical display
article whose operational authenticity and airworthiness remain unverified.
Their pass status means only that the extracted outline is fit for a later
candidate ablation. It is not a promotion decision.

The four files reserved `held_out` in the parent `provenance.csv` were never
sent to SAM2. Their current hashes still equal the pinned provenance hashes.

## Exact method

- Model: `facebook/sam2.1-hiera-small`
- Hugging Face revision: `ee5bba1d82bb8749febdf90f45e84b687142ba03`
- Checkpoint SHA-256: `6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38`
- Inference: CPU, cache-only, recorded box plus positive/negative point prompts,
  three SAM candidates per image
- Selected candidate: index 1 for every image, recorded with all three scores
  and raw alternative hashes
- Cleanup: retain only the largest 8-connected component; no blur, dilation,
  erosion, contour smoothing, hole fill, or hand-painted pixels
- Review: original-resolution source, overlay, silhouette, and all three raw
  alternatives inspected manually

`manifest.csv` binds every source hash, prompt, model revision/checkpoint,
selected and alternative mask hash, mask diagnostics, source-group reservation,
review verdict, reviewer, and review timestamp. `run.json` binds the provenance,
prompt, review, manifest, and contact-sheet hashes. `contact_sheet.png` is the
final visual review aid. `masks/` contains reviewed selected outputs, including
rejected/diagnostic masks; consumers must never infer acceptance from presence.

The separate `positive_sources_commons_qom_ablation_v1.csv` does not trust a
mask path by itself. Its three Qom rows bind the exact `run.json` and
`manifest.csv` bytes, the matching reviewed `segmentation_id`, the
`staging_pass_display_only` verdict, and each selected mask SHA-256. The source
loader permits that chain only in explicit offline-ablation mode; normal bank
construction still refuses it. Re-running this staging job changes the bound
evidence and therefore requires a new visual review and deliberate binding
update before another ablation.

## Reproduce

From the repository root, with the pinned model already cached:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python tools/stage_commons_positive_masks.py \
  --source-root data/open_assets/staging/positives/commons \
  --provenance data/open_assets/staging/positives/commons/provenance.csv \
  --prompts data/open_assets/staging/positives/commons/segmentation_prompts_v1.json \
  --reviews data/open_assets/staging/positives/commons/segmentation_reviews_v1.csv \
  --out data/open_assets/staging/positives/commons/derived_candidate_masks_v1 \
  --model facebook/sam2.1-hiera-small \
  --device cpu \
  --overwrite
```

The helper safety tests are:

```bash
.venv/bin/python -m pytest -q tests/test_positive_staging.py
```

Expected result: `11 passed`. The staging run reports six candidate images,
zero held-out images segmented, three display-only staging passes, two
occluded diagnostics, one contamination rejection, and bank authorization
`false`.
