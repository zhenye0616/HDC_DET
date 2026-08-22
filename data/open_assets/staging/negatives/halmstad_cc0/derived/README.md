# Halmstad airplane negative-mask review queue

This directory is staging only. It is not part of the frozen evaluation corpus
and none of its masks are memory-bank content.

## Provenance and grouping

The source videos and MATLAB labels come from the Halmstad University Drone
Detection Dataset at commit
`442d0c6750708cc221636f7a1fd31cbd8cb0aeb8` under CC0-1.0.
`../acquisition_manifest.json` pins the source URL, commit, license, and SHA-256
of all 39 staged source files: 18 videos, their 18 labels, the upstream README,
license, and workbook. The staging tool verifies that complete inventory before
it decodes a label, reads a frame, or loads SAM2. Missing, extra, or altered
source files fail closed.

Source groups fail closed:

- Visible airplane clips 038--048 are grouped as
  `halmstad_airplane_youtube_SK678387`, matching the source recorded in the
  upstream workbook. This tranche contains clip 038.
- Every IR airplane clip and every other visible airplane clip has a blank
  event/source field upstream. They are therefore coalesced into the single
  group `halmstad_airplane_local_undocumented` instead of being treated as
  independent clips.

No individual clip from one of these groups should be placed in a different
train/evaluation split from another clip in the same group.

## Selection and segmentation

`tools/stage_halmstad_negatives.py` decodes the paired MATLAB MCOS labels,
builds a compact temporal candidate pool, and selects candidates using bbox
scale, bbox aspect ratio (a coarse pose proxy), sensor modality, and temporal
position. Selection is capped at eight candidates per source group and one per
video. It never reads a memory bank or uses a bank score.

The nine selected frames were segmented with the locally cached
`facebook/sam2.1-hiera-tiny` image predictor on CPU. Each ground-truth bbox was
used as a box prompt; the highest-scoring SAM2 multimask was reduced to its
largest connected component.

Reproduce from the repository root:

```bash
.venv/bin/python tools/stage_halmstad_negatives.py \
  --source data/open_assets/staging/negatives/halmstad_cc0 \
  --out data/open_assets/staging/negatives/halmstad_cc0/derived \
  --segment required --device cpu --overwrite
```

The default is cache-only model loading. Pass `--allow-network` explicitly if
the checkpoint is not already cached.

Regeneration is built in a temporary sibling directory and published only
after the manifest and contact sheet are complete. With `--overwrite`, the old
queue is retained as a rollback directory until the new tree is atomically
placed. The tool refuses any output path at or below an ancestor containing
`freeze.json`, and it also refuses to replace a directory containing a nested
frozen corpus.

## Visual review result

Every mask was visually inspected using `contact_sheet.png`:

- 4 `visual_pass`: IR018, V002, V008, and V038.
- 5 `visual_reject`: IR062, IR074, V035, V049, and V050.

The rejected masks were low-information blobs at native foreground sizes of
roughly 13--34 pixels, even though all nine masks passed the existing automated
connected-component quality check. Downstream experiments must filter on
`review_status == visual_pass`; the model score and automated quality flag are
not acceptance decisions.

The staging manifest now also records descriptive shape-information metrics
computed from the largest connected component. These fields do not alter the
quality gate:

| diagnostic | visual pass (4) | visual reject (5) |
|---|---:|---:|
| bbox longest side | 101--241 px | 13--34 px |
| component area | 2,730--10,068 px | 98--281 px |
| boundary pixels | 572--1,147 | 42--92 |
| boundary complexity (`boundary / sqrt(area)`) | 8.17--11.43 | 4.24--5.49 |
| solidity (`area / convex-hull area`) | 0.446--0.814 | 0.881--0.950 |

This is a clean separation for these nine reviewed masks, but it is not a safe
automatic threshold. A label-free rule covering the rejected side (area at
most 281, at most 92 boundary pixels, boundary complexity at most 5.49, and
solidity at least 0.881) also selects 25 of the 103 frozen benchmark masks,
including 22 Shahed-136 positives. Many are genuinely tiny, compact views;
others may be useful silhouettes whose pose is naturally convex. With only
nine reviewed Halmstad examples, those cases cannot be separated reliably by
one scalar geometry rule. Skeleton endpoint counts were also rejected as an
automatic diagnostic because they changed sharply with single-pixel raster
details. Visual review therefore remains mandatory, and no production quality
threshold was changed.

`manifest.csv` records the acquisition-manifest hash, pinned dataset URL,
commit and license, source hashes, zero-based frame index, bbox, sensor, source
group and rule, selection method, SAM2 diagnostics, mask hashes, quality
metrics, and review disposition. `reviews.csv` is the explicit human-review
input used to regenerate those dispositions.
