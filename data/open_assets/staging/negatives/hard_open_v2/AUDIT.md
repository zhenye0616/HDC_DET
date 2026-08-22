# Hard open negative sources v2

Status: **reviewed staging only**. This directory contains exact open-license
originals, one pinned raster derivative, provenance, and review-only mask
candidates. It contains no bank memories and no frozen-corpus samples. Nothing
here is accepted merely because it was downloaded or segmented.

## Result

Nine reusable sources across eight indivisible source groups passed the
source-level identity, license, byte-integrity, and visual-information audit.
The tranche intentionally emphasizes non-target UAVs with planforms that can
stress a Shahed-136-only silhouette matcher.

The subsequent mask review retained two clean full-planform confusers, kept
two partial/occluded masks as diagnostics, and rejected five contaminated
masks. The clean Shahed-131 planform scores `0.756` against the live bank and
`0.774` against the two-mesh research candidate, above the nominal strict
threshold in both cases. See `VISUAL_REVIEW.md` and `reviews_v1.csv`.

| Class | Files | Groups | License(s) | Expected hardness | Source-level review |
|---|---:|---:|---|---|---|
| Shahed-131 | 2 | 2 | CC BY 4.0; US DIA public domain | very high | clean five-view geometry plus an intact recovered airframe |
| Shahed-238 | 1 | 1 | CC BY 4.0 | very high | strong nose-on delta planform; display cradle remains |
| ZALA KUB-BLA/KUB-E | 1 | 1 | CC BY-SA 4.0 | high | strong oblique flying-wing outline; display rig remains |
| ZALA Lancet | 2 | 1 | CC0 | medium-high | two complementary full-airframe underside views |
| IAI Harop | 1 | 1 | CC BY-SA 3.0 | medium-high | complete swept/canard airframe; pole touches underside |
| IAI Harpy | 1 | 1 | public-domain self release | medium | complete but side-heavy view; pedestal touches underside |
| ZALA 421-16 | 1 | 1 | CC BY 2.0 | medium-high | foreground flying wing is clear but the exhibition is cluttered |

`expected_hardness` is a pre-segmentation hypothesis based on planform and
pose, not a measured score. It must not be reported as model performance.

## Why these sources survived

- Every object has explicit identity evidence on its Wikimedia Commons file
  page, reinforced by a matching Commons category, official report, or visible
  display placard.
- Every file has an explicit reusable license on its own description page.
  Category-page licensing was not used as a substitute for per-file rights.
- Downloads are the exact current originals from `upload.wikimedia.org`, not
  thumbnails, screenshots, search-engine copies, or recompressed derivatives.
- Each downloaded byte count and decoded dimension matches the Commons API
  metadata captured during acquisition; `provenance.csv` records a local
  SHA-256 for future verification. Its final row is an explicitly declared
  raster derivative of the registered Shahed-131 SVG, not a tenth original or
  an independent source group.
- The selected airframes are large enough to support later manual review of a
  derived silhouette. Lower-information strike-video blobs and ambiguous
  wreckage were excluded from this source tranche.

No bird or conventional-aircraft files were retained. In this pass they would
have been easier than the accepted close-family and flying-wing UAV sources,
so adding them would increase volume without addressing the current hard
boundary. No delta-RC file was retained because a comparably strong combination
of clear planform, exact identity, and explicit reusable rights was not found
in the audited set.

## Source-group rules

- The two Lancet photographs were taken twelve seconds apart by the same
  photographer at Army-2020 and are one group.
- The Shahed-238 photograph uses the exact existing National Aerospace Park
  display group from the Shahed-136 positive registry. This deliberately blocks
  a positive/negative split leak from the same physical exhibit/media tour.
- A different filename, pose, uploader crop, or extracted drawing view never
  creates an independent group by itself.

## Visual review tiers

Tier A sources were sent through the separate mask-candidate review: the
Shahed-131 drawing and DIA airframe, Shahed-238 nose-on view, both Lancet views,
and KUB-E. Only the Shahed-131 drawing planform and KUB-E passed as clean full
outlines.

Tier B sources have known segmentation hazards: the Harop pole, Harpy pedestal,
and clutter/supports around the ZALA 421-16. Harop is retained only as an
explicit mount-occlusion diagnostic; the Harpy and ZALA 421-16 masks were
rejected.

The Shahed-131 DIA image also contains graphic callouts and detached parts.
Only the intact airframe is the intended future target. The technical drawing
is geometry evidence, not real-domain evidence.

## Rights and attribution

Attribution and license URLs are recorded per row in `provenance.csv`.
Share-alike sources must retain their corresponding license on any distributed
derivative. The two public-domain rows use distinct evidence: U.S. DIA public
domain for the recovered Shahed-131 and the uploader's `PD-self` release for
the IAI Harpy photograph.

## Integrity check

From the repository root:

```bash
.venv/bin/python - <<'PY'
import csv, hashlib
from pathlib import Path

root = Path("data/open_assets/staging/negatives/hard_open_v2")
with (root / "provenance.csv").open(newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
for row in rows:
    path = root / row["local_path"]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == row["sha256"], (path, actual, row["sha256"])
print(f"verified {len(rows)} registered files across "
      f"{len({row['source_group'] for row in rows})} source groups")
PY
```

Expected result: `verified 10 registered files across 8 source groups` (nine
originals plus one pinned derivative of the Shahed-131 SVG).

## Next gate

The reviewed masks remain outside the live bank and frozen corpora. A later
evaluation-corpus promotion must consume only the hash-bound `visual_pass`
rows, keep source groups indivisible, declare a calibration/evaluation split,
and produce a new freeze. This audit grants no such promotion.
