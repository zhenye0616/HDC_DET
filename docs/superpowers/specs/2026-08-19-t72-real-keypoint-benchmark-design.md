# Real-footage barrel-point benchmark and render-restricted display pose

> **Historical design record.** It identified the real-footage evidence gap
> but did not qualify the projected annotation. The current barrel-tip overlay
> is demo-only and display-only; it is not automatic pixel point matching.
> See `docs/NEXT_SPRINT_POINT_LOCK.md` for the successor direction.

Date: 2026-08-19
Scope: T-72 only. Display/explainer path only — the detection verdict is untouched.

## Problem

The part-point overlay claims 0.83 canonical-px placement accuracy for BARREL.
That figure was measured **render-to-render**, in a leave-one-out sweep where
both the query and the winning memory are synthetic renders carrying a known
mesh pose. It has never been measured on real footage, which is the only regime
the overlay is actually used in.

Two measurements taken 2026-08-19 show the figure does not transfer.

**Placement is materially worse on real masks.** On the 48 hand-QA'd, held-out
pier silhouettes:

| silhouette source | gate blocks | tip inside mask | tip off by >10 px |
|---|---:|---:|---:|
| render (control) | 55% | 83% | **0%** |
| real T-72, on-target | 44% | 51% | **29%** |

**The cause is pose provenance.** Bank memories carry `pose_confidence`:

- 2,027 render memories: `known` — pose comes from the mesh that produced them.
- 209 real memories: `estimated` — pose was *inherited* from whichever render
  the harvested silhouette best matched.

On real T-72 frames a **real** memory wins 42/48 times (88%). So the runtime
places the barrel using a second-hand pose: a real query matches a real memory
whose own pose was guessed by the same silhouette matching that is already
known to be weak on real footage. The error compounds silently, and nothing in
the record tells an operator which kind of pose drew the dot.

This is a distinct mechanism from the 2026-08-17 roll-ambiguity finding, which
was also measured render-to-render.

A third fact rules out the cheap fix: the best *render* memory appears in the
top-12 for only **54%** of real frames (median rank 11), and where both exist
the top-1 and best-render poses disagree by a median of **15°** on the worst
axis. Preferring a render from the existing top-K is therefore not viable —
a separate render-restricted query is required.

## Goal

Make the barrel point trustworthy on real footage, and prove it with a number
measured on real footage.

Explicit non-goal, per the 2026-08-19 instruction: part points do **not** enter
the detection verdict. `tests/test_partpoints_isolation.py` continues to enforce
this and must pass unchanged.

## New evidence: DJI_20250306125650_0002_W.MP4

161 s, 1920×1080, 30 fps, 607 MB, recorded 2025-03-06 12:56.

A T-72 driving a narrow track through overgrown terrain past brick buildings and
concrete revetments, filmed from a following drone at varying altitude. This is
a **different site and a different day** from the existing pier clips
(2025-03-05). It is the first independent-session T-72 footage in the project,
which matters because the existing 209 real memories were shown to memorise
their session: they lift same-session frames 0.667 → 0.833 but held-out clips
only 0.669 → 0.675.

## Design

Four components. Components 1–3 produce the missing measurement; component 4 is
the fix it justifies.

### 1. Clip staging

Following the existing `footage/README.md` convention:

- Full source → `footage/clips/source/DJI_20250306125650_0002_W.MP4`
- Two 20 s eval windows → `footage/clips/real/t72_range_a20s.mp4` and
  `t72_range_b20s.mp4`, chosen by inspection so that window **a** is a
  large/oblique view of the tank and window **b** is a small/near-top-down view.
  These bracket the two regimes where placement behaves differently.
- `footage/README.md` gains a row per window with its manual seed box in
  processed coordinates at long-side 1024, matching how every other clip is
  recorded.

`footage/` is gitignored, so this is a local staging step; the README entry is
the durable record.

### 2. `tools/label_barrel_gt.py` — ground truth

Produces barrel-tip ground truth independently of the bank, the annotation
sidecar, and the pose — so it can serve as a yardstick for placement.

For each sampled frame (6 fps, the runtime's own rate):

1. Run the real SAM2 path to get the match silhouette, exactly as the runtime
   would.
2. Normalise to the canonical 64×64 frame and isolate thin structure by
   `mask AND NOT opening(mask, disk(2))` — the same operator that was shown to
   reproduce the real-footage score collapse when removed.
3. Keep the largest thin component; its endpoint furthest from the hull centroid
   is the proposed barrel tip, mapped back to image coordinates.
4. Frames with no qualifying thin component are recorded as
   `barrel_visible: false` rather than dropped, so the benchmark can report
   coverage honestly.

Output: `data/annotations/gt/<clip>.barrel.json` plus a contact sheet with the
proposed tip drawn, for accept/reject review. Only accepted frames become GT.

**Known bias, recorded in the artifact:** this method can only produce a tip
where the mask retained the barrel. Frames where segmentation lost the barrel —
the hardest cases — are structurally absent from the positive GT set. Reported
accuracy is therefore an optimistic bound, and the JSON carries this note.

**Circularity constraint:** because GT position comes from mask geometry, this
benchmark can evaluate annotation-mapped placement (the current design and
component 4) but **cannot** evaluate a future geometry-driven placement method,
which would share the extraction. That option is recorded below and requires
hand-labelled points.

### 3. `tools/eval_partpoints_real.py` — the benchmark

For every accepted GT frame, run the current placement path and report:

- placement error in image px and canonical px,
- the ambiguity gate's decision and the resulting coverage,
- **error split by pose provenance** (`known` vs `estimated`) — the split that
  makes the diagnosis falsifiable rather than assumed,
- error against target long side, to separate a resolution effect from a pose
  effect.

Emits `footage/runs/t72_keypoint_real/REPORT.md` + `report.json`, following the
existing campaign-report convention.

This is the first real-footage placement number in the project. If it shows
`estimated`-pose frames are *not* worse, component 4 is not built and the
diagnosis is rewritten.

### 4. Render-restricted display pose

Identity and display pose are separated. The verdict path does not change.

- **Identity** — top-1 over the whole bank, byte-identical to today. Score,
  verdict, and `rec["pose"]` are untouched.
- **Display** — a second, render-restricted argmax supplies the pose used to
  place points, so a dot is always drawn from a first-hand mesh pose.

New in `partpoints.py`:

```
display_pose(bank, mask) -> (pose, source)
    source in {"render_query", "top1_fallback", "none"}
```

It selects `argmax` of `bank.score_vector(mask)` restricted to rows where
`pose_confidence == "known"`, caching the row index set per bank. When a bank
has no such rows it falls back to the top-1 pose and says so. It never raises;
`place_safe`'s contract is preserved.

`place()` keeps its current pure signature `(mask, pose, annotation, parts,
gate)` and stays independently testable. `pipeline.py` calls `display_pose`
and passes the result in, then records `pose_source` and `display_pose` on the
`part_points` record so the console can state which pose drew the dot.

`HDC_PART_STRICT_POSE=1` suppresses placement entirely unless the pose is
first-hand — the strict demo mode, off by default.

### Why not the alternatives

- **Provenance gate alone** (refuse `estimated` poses): correct but coverage
  collapses to ~12% of real frames. Retained as the env flag above.
- **Geometry places, bank labels** (put the dot on the mask's own protrusion
  tip): likely the most accurate design, but unmeasurable against the GT chosen
  here, and it changes what a dot means. Recorded as future work gated on
  hand-labelled points.

## Testing

- `tests/test_partpoints_isolation.py` — passes **unchanged**. This is the
  contract that the verdict never reads the overlay.
- `tests/test_partpoints.py` — extended: `display_pose` returns a `known`-pose
  row on a mixed bank; falls back with `source="top1_fallback"` on an all-real
  bank; returns `(None, "none")` cleanly on an empty mask; `place()` behaviour
  is unchanged for a given pose.
- New `tests/test_barrel_gt.py` — the thin-structure tip extractor finds the
  spike on a synthetic hull-plus-barrel mask and reports `barrel_visible:
  false` on a bare hull.
- Regression: `uv run python -m pytest` green before any claim of completion.

## Risks

- **Optimistic GT.** Stated above and carried in the artifact. Closing it needs
  hand-labelled tips on mask-failure frames.
- **Thin evidence base.** Two windows from one new clip. This doubles the number
  of T-72 sites from one to two; it does not make the result general.
- **SAM2 on MPS is not run-to-run deterministic** (drift of a few thousandths).
  GT extraction and the benchmark must run against frozen masks written once,
  not re-propagated per evaluation, or the numbers will not be comparable.
- **Frame indexing.** `frames_from_video` yields *native* indices (0, 5, 10 …)
  and `run.json` records use the same. Both tools must join on `rec["index"]`,
  never on list position. An earlier analysis produced a completely false
  conclusion from exactly this mistake.
