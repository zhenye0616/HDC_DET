# Shahed-136 open-source memory-bank program

Status: **candidate research only; `data/bank.npz` was not changed.**

## Plain-English result

Open-source data can improve this system substantially, but it cannot yet
support the promise “match a Shahed-136 in any setting.” The limiting evidence
is now diverse clean operational Shahed-136 observations plus information that
can distinguish close-family airframes when their normalized silhouettes
overlap. More negatives make the claim measurable and help set a safe
threshold; they do not add missing Shahed shapes to the positive memory bank.

The first open-data pass produced three important negative results:

1. A second downloadable mesh was not a dimensionally credible Shahed-136 and
   was quarantined.
2. Five views from an open technical drawing never improved any benchmark
   query.
3. A boundary-heavy descriptor made separation much worse. The original
   filled-mask cosine was selected in every source-group-held-out fold.
4. A clean Shahed-131 top planform scored `0.756` against the live bank and
   `0.774` against the two-mesh candidate, above the nominal strict threshold.
   A Shahed-136-only guarantee is therefore not available from the current
   scale-normalized silhouette alone.

Those are useful outcomes: the pipeline now rejects attractive but harmful
data and feature changes instead of silently making the live bank larger.

## What is implemented

- `src/hdc_det/asset_registry.py` is a strict identity, license, SHA-256,
  lineage, source-group, and review registry. Render meshes and real/drawing
  mask rows must bind to the exact eligible registry asset; a filename cannot
  make something a Shahed memory.
- `src/hdc_det/bank_builder.py` now requires every deployable real/drawing row
  to state exactly `bank_inclusion_authorized=true`; missing values and boolean
  aliases fail closed. Offline ablations require exact `false`, exact
  `offline_descriptor_ablation_only` intent, and a complete cryptographic
  chain from source row to evidence `run.json`, evidence `manifest.csv`, one
  accepted review row, and the selected mask bytes. The Qom rows bind their
  SAM staging evidence; the drawing rows bind a separate deterministic
  drawing-review bundle. The old/new ledger and evidence hashes are recorded
  in `data/open_assets/source_authorization_upgrade_v2.json`; historical
  experiment artifacts were deliberately not rewritten.
- `tools/render_sweep.py` records the input mesh hash, static axis alignment,
  pose convention, grid, Blender version, and a hash of the complete render
  configuration.
- `src/hdc_det/render_provenance.py` verifies that configuration, the complete
  PNG inventory, every decoded alpha mask, and every individual PNG SHA-256
  before candidate construction. Both 3,744-view dense sweeps were upgraded
  from schema 1 to this per-PNG schema 2 without changing image bytes.
- `src/hdc_det/multi_geometry_builder.py` builds only clean exact-cosine
  candidates, preserves identical views from different audited lineages as
  evidence, rejects fewer than two independent lineages, and refuses the live
  bank path.
- `src/hdc_det/shape_descriptor.py` and
  `src/hdc_det/descriptor_weight_sweep.py` provide isolated feature ablations
  without changing runtime behavior. Descriptor schema 2 binds the descriptor
  matrix, pose matrix, complete canonical metadata table, and every individual
  descriptor row. Schema-1 files remain historical artifacts and must be
  rebuilt rather than silently trusted.
- `src/hdc_det/consensus.py` implements adjacent-pose and independent-lineage
  evidence. It reports consensus as unavailable when the bank cannot supply
  the required evidence; it does not silently fall back to max score.
- `src/hdc_det/output_safety.py` now guards every candidate bank, sidecar,
  descriptor, positive-mask staging tree, evaluation report, and query output.
  The live bank, preserved baselines, source inputs, and any path inside or
  above a frozen corpus fail before data loading or file creation.
- Positive-mask staging builds and validates a fresh sibling tree before an
  atomic publish, with rollback if replacement fails. Mixed-case spellings of
  a source group compare as the same group in leakage and held-out checks.
- Open negative ingestion is kept in a staging/review path. Negatives are
  calibration/evaluation data only, never positive memories.
- `src/hdc_det/hard_negative_staging.py` and
  `tools/stage_hard_open_negative_masks.py` verify exact source bytes and
  licenses, bind one manual target box per raster, load the pinned SAM2 model
  offline, and transactionally publish only review-pending masks. The tool
  cannot authorize bank or evaluation inclusion.

## Geometry audit

The CC BY 4.0 five-view drawing gives a stated span/length ratio of
`2.50 / 3.35 = 0.7463` and is used as an audit reference.

| Geometry | Span/length | Decision | Reason |
|---|---:|---|---|
| Sketchfab Chenzoss `af8ac3d` | 0.7567 | accepted | 1.4% from the technical reference |
| Sketchfab Faintastic `bc87541` | 0.7307 | accepted for research | 2.1% from the technical reference; complete isolated airframe |
| Sketchfab MG `92a87f5` drone object | approximately 0.569 | rejected | composite scene; isolated drone is approximately 23.7% from the reference |
| Commons/Idmental STL | 0.9846 | rejected | approximately square planform; 31.9% from reference |

The two dense sweeps were rendered with the same 256-pixel renderer contract
and all 3,744 poses. Their same-pose filled-mask cosine averaged `0.792`, which
is further evidence that the rejected mesh is not just a differently
tessellated copy of the accepted shape. It is not allowed to create fake
cross-lineage consensus.

Two user-supplied Sketchfab archives are now byte-bound under
`data/open_assets/staging/geometry_queue_v2/`. The Faintastic FBX imports as
41,856 triangulated faces and passed dimensional and visual review. The MG GLB
imports as 77,168 faces, but its scene also contains reference panels and a
launch/support assembly; the isolated drone itself fails the dimensional
check. The archive receipt deliberately records that the original publisher
download origin is not authenticated by a receipt, so the destination filename
is not treated as proof of origin.

Nabiyarov remains quarantined without archive bytes as presumed Idmental
lineage: its public metadata repeats the same name, 71,238 faces, 35,752
vertices, five materials, and one animation only four days after the Idmental
upload. It is not counted as a third independent geometry.

The reusable Blender audit is ready in `tools/audit_mesh.py`. It verifies exact
ZIP membership, publisher metadata and license binding, API/import counts,
surface-weighted dimensions, topology, and complementary transform-invariant
lineage signatures. It has been validated against the accepted Chenzoss model
(ratio `0.7567`, pass) and rejected Idmental/Commons model (`0.9846`, fail).
Neither audit claims independent authorship merely from a missing fingerprint
collision. Chenzoss and Faintastic are accepted as distinct declared geometry
lineages for research, while MG, Idmental, and Nabiyarov remain excluded.

## Frozen-corpus results

The primary comparison uses 99 quality-qualified masks: 50 Shahed positives
and 49 confusers. AUC measures ranking across all thresholds. Values at a
fixed `0.50` threshold are retained only to compare with the current system;
that threshold is not a newly calibrated operating point.

| Candidate | AUC | Recall at 0.50 | FPR at 0.50 | Decision |
|---|---:|---:|---:|---|
| Current live HDC/RFF bank | 0.797 | 70% | 22.4% | keep unchanged; known class contamination |
| Existing clean exact-cosine candidate | **0.809** | 58% | 16.3% | current clean baseline |
| Existing train-enriched candidate | **0.825** | 68% | 18.4% | best ranking, but real-positive coverage is still weak |
| Fair 256px Chenzoss rerender + five drawing views | 0.797 | 58% | 18.4% | reject; no improvement |

The five drawing memories did not improve a single query over the render-only
version.

The clean and train-enriched source ledgers were upgraded in place to the
explicit authorization schema, but their preserved NPZ and sidecar artifacts
were not rebuilt. The sidecars therefore retain the source-manifest hashes
from the historical builds, while the current ledgers have new hashes. This
is an intentional metadata migration, not evidence that the old NPZ bytes
were reproduced. `data/bank_sources/authorization_upgrade_v2.json` records
both old and new hashes; any rebuild must use new candidate output paths and
will carry a new build-configuration hash.

### Open-v2 benchmark extension

The four visually accepted Halmstad airplane masks are now frozen in a new,
separate `shahed136_open_v2` corpus. V1 remains byte-for-byte unchanged. V2
contains 107 masks across 12 source groups: 54 positives and 53 confusers. The
quality-qualified primary population is 50 positives and 53 confusers.

| Existing bank | Qualified AUC on open v2 | Recall at 0.50 | FPR at 0.50 |
|---|---:|---:|---:|
| Current live HDC/RFF | 0.810 | 70% | 20.8% |
| Clean exact-cosine | 0.822 | 58% | 15.1% |
| Train-enriched exact-cosine | **0.836** | **68%** | 17.0% |

All three banks rejected all four added fixed-wing masks at `0.50`; their
maximum scores were `0.433`, `0.383`, and `0.405`, respectively. The higher
v2 AUC values do not mean the banks improved—the bank bytes are identical and
the new negatives are relatively easy. V2 is a broader measurement set, not
a retrospective model gain.

### Descriptor ablation

| Shape representation | Qualified AUC | Recall at descriptive same-corpus ≤5% FPR |
|---|---:|---:|
| Fill only | **0.797** | **36%** (18/50, 2/49 false positives) |
| 50% distance + 40% contour orientation + 10% fill | 0.546 | 4% (2/50, 2/49 false positives) |

A deterministic 0.25-simplex weight grid plus the original descriptor was
selected independently in 10 leave-one-source-group-out folds. Fill-only won
all 10. Out-of-fold recall was 32% and FPR was 6.1%; the small number of source
groups makes this diagnostic, not a deployable threshold.

Raw scores from those folds are not pooled into a deployable AUC: each fold
may select a different descriptor weight, so its score scale is different.
The report keeps that pooled value only under an explicitly non-deployable
diagnostic label, reports per-fold AUC when a held-out group has both classes,
and uses thresholded out-of-fold confusion for the selection procedure.

The most important result is the worst-group failure: the held-out Salalah
and roadside positive groups both had 0% recall at thresholds learned from the
other groups. A pooled AUC near 0.80 therefore does not support the “any
setting” requirement.

The boundary representation failed because it amplified the synthetic
wrong-airframe silhouettes while reducing scores for difficult real Shahed
groups. Boundary information is therefore not added to the runtime bank.

### Decision-rule ablation

On the fill representation, averaging the global top 12 improved AUC from
`0.797` to `0.810`, and adjacent-pose support reached `0.804`. Neither method
improved the descriptive recall at ≤5% FPR over max score on this small corpus.
The subsequently accepted Faintastic geometry supplies a second audited
lineage, so true cross-lineage consensus is now mechanically available. On the
quality-qualified v1 population it raised two-mesh max AUC from `0.775` to
`0.789`, but remained below the `0.797` Chenzoss-only baseline and reduced
descriptive same-corpus ≤5% FPR recall from 34% to 2%. All queries, including
confusers, obtained two-lineage and neighboring-pose support. Consensus remains
diagnostic-only pending a rule that improves held-out recall and a separate
calibration/evaluation split.

## Open real-positive ceiling

Wikimedia Commons provides useful intact/display, landed, and recovered-airframe
photographs with per-file open licenses. They add real manufacturing and
camera-domain variation, but most are static displays or post-impact objects,
not operational flight. Files from the same event or physical exhibit must be
one indivisible `source_group`; correlated photographs are not independent
evidence.

The first curation pass treats display-airframe observations as
`physical_display_article; operational_authenticity_unverified`. At least one
entire event group is reserved for evaluation before any masks from the other
groups can be considered for a candidate bank. No downloaded photograph is
automatically a memory.

Ten exact Commons originals were retained under CC BY 4.0 in five indivisible
source groups. Six candidate-side images were segmented with a pinned,
cache-only SAM2 checkpoint. Strict visual review retained three Qom masks as
display-only ablation candidates, marked two field masks diagnostic-only due
to vegetation/person occlusion, and rejected one museum mask due to stand and
pedestal contamination. The four held-out originals were not used while the
candidate was built.

Adding all three Qom display masks to the isolated fill-only candidate changed
the score of **zero** out of 103 v1 queries and zero out of 107 open-v2
queries. They therefore add bank size and correlated display evidence but no
measured coverage. They remain outside the runtime bank.

The four untouched Commons originals were then evaluated against the fixed
baseline and Qom candidate without tuning. Strict review found no clean mask:
the two Kermanshah views contain cradle/engine boundary contamination, and the
two NPU recovery views are blurred, occluded, or physically damaged. They are
diagnostic-only rather than clean recall evidence. On all four, the Qom
candidate produced exactly zero score improvement, changed zero winners, and
never made a Qom memory the best match. The complete held-out audit is in
`data/open_assets/staging/positives/commons/derived_heldout_eval_masks_v1/`.

Open sources therefore help with planform and construction diversity, but
they do not presently cover enough small, distant, nose-on, steep-angle,
thermal, motion-blurred, or partially occluded operational Shahed observations
to prove “any setting.”

An additional operational-only sweep retained two exact reusable Commons
videos and still found **zero clean bank exemplars**. A public-domain Belgorod
security-camera clip has two pre-impact delta frames, one mostly complete at
roughly 70×50 pixels, but identity is only moderate and the event is sealed as
held-out diagnostic evidence. A 60-second CC BY 4.0 Ukrainian Border Guard
video is genuinely operational, but its target is an unresolved tiny blob and
the primary text identifies only generic Russian kamikaze drones. Both source
groups are explicitly held out with `bank_inclusion_authorized=false` under
`data/open_assets/staging/positives/operational_open_v2/`.

## Open negative program

The pinned Halmstad CC0 drone-detection dataset contributes 18 conventional
airplane clips across RGB and infrared, with 5,708 frames and MATLAB bounding
boxes. A deterministic selector chooses a small, diverse review set by source
group, target size, aspect ratio, and sensor. SAM masks are generated from the
published boxes only to create review candidates; every mask still requires a
human accept/reject decision.

The first run selected nine candidates. Four passed visual review (`IR018`,
`V002`, `V008`, and `V038`) and five were rejected as low-information blobs.
All nine had passed the existing automated component-quality check, so model
score and the old quality flag are explicitly insufficient for acceptance.
The reviewed contact sheet and hash-bound manifest remain under
`data/open_assets/staging/negatives/halmstad_cc0/derived/`.

As a staging-only diagnostic, all four accepted masks scored below the loose
`0.50` threshold for every current candidate: the live bank maximum was
`0.433`, the clean candidate maximum `0.383`, the train-enriched maximum
`0.405`, and the open rerender candidate maximum `0.384`. This tranche expands
real fixed-wing coverage but does not expose the hard overlap currently seen
with the synthetic wrong-airframe controls.

The existing frozen v1 corpus was never edited. The four accepted masks are
now included in the separate hash-bound `footage/eval_corpus_shahed136_open_v2`
freeze. The three clips with undocumented recording provenance fail closed
into one source group; the separately documented clip remains another group.
This tranche improves fixed-wing false-positive measurement; it cannot improve
positive recall by itself.

A hard-confuser tranche adds nine exact, per-file licensed Commons originals
across eight indivisible source groups: Shahed-131, Shahed-238, KUB-E, two
correlated Lancet views, Harop, Harpy, and ZALA 421-16. A pinned raster
derivative of the Shahed-131 SVG remains in the same source group. Nine masks
were generated with the hash-bound offline SAM2 checkpoint. Human review kept
two clean full-planform masks (Shahed-131 drawing and KUB-E), retained the
clipped Lancet and mount-occluded Harop only as diagnostics, and rejected five
contaminated masks. All nine had passed the automated quality flag, again
showing that visual review is mandatory.

The Shahed-131 mask is the strongest negative found so far: every current bank
scores it above `0.75`, and the two-mesh candidate reaches `0.774`. KUB-E sits
just below the loose threshold at approximately `0.49`. These are reviewed
staging diagnostics, not frozen benchmark results; no mask was added to a
positive bank or frozen corpus. The evidence and review are under
`data/open_assets/staging/negatives/hard_open_v2/`.

## Promotion rule

A new bank can replace `data/bank.npz` only when all of these are true:

1. Every positive memory is confirmed Shahed-136, high information, clean,
   hash-bound, licensed, reviewed, and assigned to a source group.
2. At least two accepted meshes have independently audited geometry lineages.
3. Bank and benchmark share no source group; the evaluator fails closed on
   overlap.
4. Source-group-held-out Shahed recall improves at a declared confuser FPR,
   with no material worst-group regression.
5. Thresholds are learned on calibration groups and reported once on untouched
   evaluation groups. Same-corpus oracle thresholds never become production
   thresholds.
6. Degraded masks are used for query-side robustness tests, not stored as
   low-information memories.

The Chenzoss + Faintastic candidate now passes rule 2, as well as the clean
memory and leakage checks, but it fails rules 4 and 5. At the fixed `0.50`
evaluation threshold, recall remained 58% while v1 FPR rose from 18.37% to
24.49%; worst-group FPR rose from 41.67% to 50%. No threshold was learned on
calibration groups and reported once on untouched evaluation groups. The
same-corpus oracle values remain diagnostic and are not deployable. The frozen
v1 and open-v2 corpora were unchanged, and no live promotion occurred. The
complete decision record is
`data/open_assets/experiments/multi_chenzoss_faintastic_v1.DECISION.md`.

## Reproduction

Validate the open-asset ledger:

```bash
.venv/bin/python tools/asset_registry.py validate \
  --registry data/open_assets/assets.csv
```

Verify both ablation evidence chains without granting production-bank use:

```bash
.venv/bin/python - <<'PY'
from hdc_det.bank_builder import load_source_manifest

for manifest in (
    "data/open_assets/positive_sources_open_v1.csv",
    "data/open_assets/positive_sources_commons_qom_ablation_v1.csv",
):
    _, _, counts = load_source_manifest(
        manifest,
        asset_registry="data/open_assets/assets.csv",
        allow_ablation_only=True,
    )
    print(manifest, counts)
PY
```

Calling the same loader without `allow_ablation_only=True` must refuse both
manifests. Normal bank construction never enables that option.

Verify that the render-set ledger correctly refuses a one-lineage consensus
build:

```bash
.venv/bin/python - <<'PY'
from hdc_det.multi_geometry_builder import load_render_set_manifest
load_render_set_manifest("data/open_assets/render_sets_v1.csv")
PY
```

Build a new schema-2 descriptor artifact (historical schema-1 artifacts fail
closed because they do not bind poses and metadata):

```bash
.venv/bin/python tools/descriptor_ablation.py build \
  --render-sets data/open_assets/render_sets_v1.csv \
  --asset-registry data/open_assets/assets.csv \
  --artifact-out /tmp/shahed136_boundary_v2.npz \
  --sidecar-out /tmp/shahed136_boundary_v2.memories.csv \
  --report-out /tmp/shahed136_boundary_v2.build.json
```

Re-run the descriptor weight diagnostic to new output paths:

```bash
.venv/bin/python tools/descriptor_ablation.py weights \
  --artifact /tmp/shahed136_boundary_v2.npz \
  --frozen-corpus footage/eval_corpus_shahed136_open_v2 \
  --cache-out /tmp/shahed136_weight_groups.npz \
  --report-out /tmp/shahed136_weight_sweep.json \
  --predictions-out /tmp/shahed136_weight_oof.csv
```

Verify the expanded immutable corpus:

```bash
.venv/bin/python tools/eval_corpus.py verify \
  --corpus footage/eval_corpus_shahed136_open_v2
```

Run the complete test suite before considering a candidate promotion:

```bash
.venv/bin/python -m pytest -q
```
