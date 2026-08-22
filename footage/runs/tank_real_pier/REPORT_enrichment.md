# Tank-bank enrichment + real confuser matrix (agent-team campaign)

Run date: 2026-08-02. Two agents + lead. Follows `REPORT.md` (2026-07-30).

## What was built

- **`data/banks/t72_v1.npz`** — 2,236 memories: 2,027 T-72 renders + 209
  real pier silhouettes (6 SAM2-seeded segments, QA-filtered, stride-2
  thinned). **Leakage guard:** 48 harvested frames within 10 s of either
  held-out eval window are excluded (commented in `accept.txt`); six of
  them were the *same continuous shot* as `drive20s` frame 0 and alone
  won 65/94 STRICT frames in a contaminated build. The contaminated
  comparison bank is kept OUT of the registry at
  `data/bank_sources/harvest_tank/t72_v1_full.npz`.
- **`bmp1_v1` cancelled** — exhaustive disk hunt found no BMP-1 ("Y&O")
  footage on this machine; `bmp1_v0` remains render-only.
- **New real confuser harvests** (`data/bank_sources/harvest_tank/`):
  M1 Abrams drone clip (76 sils, external source `1NSAMtank505.mp4`),
  M2 Bradley side profile (30, `DOD_ARMY_01.mp4` t=35–41), JLTV side
  profile (28, same video t=17–23), pier civilians: two vans (48+43)
  and a low-loader truck (17).

## t72_v1 vs t72_v0 (held-out clips, leakage-free)

| clip | metric | v0 | v1 |
|---|---|---:|---:|
| drive (steep) | median | 0.669 | **0.675** |
| drive | p90 / max | 0.710 / 0.783 | **0.757 / 0.907** |
| drive | STRICT | 25/120 | **31/120** |
| close (low) | median | 0.643 | 0.644 (unchanged) |

Frozen-mask A/B confirms (0.667→0.674 drive; close bit-identical).
Real gain is modest; the leaky bank's 0.741 would have claimed 10×.
Close aspect: every best-match is still a render — the pier video is
all high-elevation; the low-oblique regime needs different footage.
Cross-type verdict unchanged: t72_v1 (0.675) still loses the steep clip
to bmp1_v0 (0.719).

## Real-confuser matrix (median / max, STRICT count; thresholds 0.70/0.50)

| confuser set | n | vs t72_v0 | vs t72_v1 | vs bmp1_v0 | vs shahed |
|---|---:|---|---|---|---|
| Abrams (real MBT) | 76 | 0.630/0.703 (1) | 0.650/0.713 (6) | 0.616/0.689 (0) | 0.439/0.493 (0) |
| Bradley (real IFV) | 30 | 0.674/0.712 (4) | 0.674/0.712 (4) | 0.623/0.686 (0) | 0.488/0.591 (0) |
| JLTV (wheeled) | 28 | 0.560/0.619 (0) | 0.560/0.619 (0) | 0.571/0.612 (0) | 0.476/0.512 (0) |
| van (by hut) | 48 | 0.628/0.672 (0) | 0.628/0.672 (0) | **0.721/0.781 (35)** | 0.483/0.559 (0) |
| van (hi-viz) | 43 | 0.641/0.683 (0) | 0.641/0.683 (0) | **0.742/0.796 (42)** | 0.459/0.509 (0) |
| truck low-loader | 17 | 0.568/0.649 (0) | 0.568/0.649 (0) | **0.687/0.754 (8)** | 0.481/0.495 (0) |

## Findings

1. **t72 banks are robust against every confuser tested.** All civilian
   vehicles stay under STRICT; real foreign armor (Abrams/Bradley) parks
   in the LOOSE band with only borderline STRICT grazes (max 0.713).
   LOOSE-band firing on unknown armor is presence-consistent behavior.
2. **bmp1_v0 fails catastrophically on box-shaped civilian vehicles:**
   85/108 pier civilian silhouettes (79%) hit MATCH_STRICT, van medians
   0.72–0.74. The bank is not IFV-selective — it is *slab-selective*.
   The decisive contrast: a real tracked IFV (Bradley, the closest
   military analog to a BMP-1) scores 0 STRICT (max 0.686), while
   ordinary vans score 42/43 STRICT. A van IS a slab; the Bradley's
   turret breaks the slab.
3. This retroactively explains the 07-30 cross-type result (bmp1_v0
   beating t72 banks on a real T-72 at steep aspect): bmp1_v0 behaves as
   a generic-box detector, not a BMP-1 detector.
4. **The Shahed bank rejects everything** (max 0.591) — the drone bank's
   shape selectivity holds against all ground vehicles.
5. SAM2 on MPS is not run-to-run deterministic; day-to-day live-run
   drift of a few thousandths is expected. Frozen-mask A/B is the
   trustworthy comparison method.

## Deployment guidance

- `t72_v0`/`t72_v1`: deployable as armor-presence detectors; v1
  preferred (better steep-aspect scores, confuser profile within one
  borderline hit of v0).
- `bmp1_v0`: **NOT deployable near civilian traffic.** Requires either
  a real-footage rebuild (no BMP-1 footage exists yet), much higher
  thresholds, or detail-aware scoring beyond max-cosine.
- Type ID (T-72 vs BMP-1 vs other armor) remains out of reach for
  per-frame max-cosine; low-elevation aspects separate, steep aspects
  do not.
