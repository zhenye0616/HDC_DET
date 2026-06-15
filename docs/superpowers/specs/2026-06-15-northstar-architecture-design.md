# North-Star Architecture — Vision (design-level, no code)

**Date:** 2026-06-15
**Status:** Approved (brainstorming session)
**Artifacts:** `pipeline_northstar.png` (this vision) · `pipeline_diagram.png` (current system, for side-by-side)

## Purpose

A design-level map of where the HDC drone-detection pipeline is headed — for
slides, the writeup, and to fix build order. **This is a vision artifact, not
an implementation plan.** No code is written from this document; each
component below earns its own spec → plan → build cycle later, and only after
the validation gate (below) passes.

Deliberately **single-sensor, HDC-centric**: a parallel conventional object
detector was considered and excluded. The argument the diagram makes is *for*
shape-similarity as the one detection principle, extended in three directions —
temporal, confirmation, and multi-airframe — not hedged with a second detector.

## Scope

Three expansions on top of today's pipeline, plus one cross-cutting gate:

1. **Multi-airframe bank** (offline side)
2. **Tracker + temporal fusion** (runtime)
3. **Stage 3 structural alignment** (runtime confirmation tail)
4. **Validation gate** (cross-cutting rail — see §3; added during design)

Out of scope: a parallel conventional detector; any multi-bank / kernel-variant
fidelity scheme (rejected by calibration — strict/loose thresholds remain the
only fidelity knob); changes to the frozen encoder constants.

## Design decisions and rationale

The spine and the bank topology were cross-checked with an external consult
(Codex / gpt-5.5, reasoning effort xhigh). It converged independently on the
same recommendations; its refinements are folded in below and attributed.

### §1 Runtime spine: track-centric loop

The runtime reorganizes from a per-frame classifier into a **tracking
pipeline**:

```
full-frame SAM (every Nth frame, DISCOVERY ANCHOR)
  → unified bank query → (score, airframe, pose, top1–top2 margin)
  → track manager (associate hit / spawn TENTATIVE)
  → temporal fusion (accumulate per-track evidence)
  → promote TENTATIVE → CONFIRMED
  → Stage 3 alignment (once, on confirmation)
  → track-level verdicts + operator overlay
```

**Why track-centric over the alternatives:**

- The existing `MATCH_LOOSE` band *already* means "track & re-query," not
  "maybe alert this frame." Track-level verdicts are the natural home for that
  semantics — a single weak frame no longer has to decide alone, which is
  exactly the few-pixel / fog regime the loose band was designed for.
- Rejected — **stateless EMA smoothing**: too weak. It blurs scores but solves
  none of identity, missed detections, lifecycle, occlusion, duplicate
  segments, or promotion/drop rules.
- Rejected as the *primary* spine — **tracker-as-ROI-proposer**: it attacks the
  SAM bottleneck but couples discovery to motion priors, risking missed
  newly-appearing targets. Kept as a **guarded secondary mode**: full-frame SAM
  stays the discovery anchor; tracker ROIs only reduce intermediate-frame work
  for *existing* tracks. Shown on the diagram as a dashed optimization path.

**Tracker must be uncertainty-aware** (Codex): a CONFIRMED track *decays*
through misses rather than vanishing; a TENTATIVE track requires *repeated*
evidence, not one high-ish loose hit. Camera motion, small targets, and
segmentation jitter otherwise cause unstable promotions.

**SAM compute policy** (Codex): SAM (~8–13 s/frame on laptop MPS) remains the
bottleneck. The track-centric loop helps by running it less often, but the
design must include an explicit cadence policy — adaptive full-frame discovery
beat, ROI refresh for active tracks, and a forced full-frame pass after camera
motion or tracker uncertainty.

### §2 Multi-airframe bank: one unified labeled index

Extend the bank to Shahed-131, Mohajer, etc. **One frozen encoder, unbundled
view-level hypervectors, dot-product search — unchanged.** All airframes live
in **one logical matrix** with per-row `(airframe, pose)` labels; a single
batched similarity pass and global argmax returns `(score, airframe, pose)`.

- Per-airframe banks are an organizational detail only — computationally
  identical to querying blocks of the same matrix. Physically shard for
  memory/loading if useful, but architecturally treat it as one labeled index.
- Report **top-1 vs top-2 margin**, especially across similar airframes, and
  carry **best score per airframe**. Type-specific thresholds if real-data
  calibration shows the score distributions differ.
- **Ambiguity state** (Codex): when the top airframe scores are close, emit
  "Shahed-like / ambiguous" rather than overclaiming type. Similar silhouettes
  legitimately share views.

### §3 Validation gate: close the synthetic→real gap

The dominant unvalidated risk is the synthetic-to-real gap — everything to date
is rendered/composited and has never been tested on real Shahed imagery. The
gate is drawn as a **validation rail feeding the offline/config side**, plus a
visible **gate between "synthetic-developed capability" and "trusted runtime
expansion":**

```
real imagery → live path (SAM → encode → query)
  → measure score distributions (per-airframe & vs real distractors)
  → re-tune strict/loose/confirm thresholds + flag systematic false positives
  → feeds back into offline thresholds / bank config
```

**Why it is on the map as a gate, not a caption** (Codex's framing, adopted):
in a vision artifact, *"captions get treated as caveats; boxes and arrows get
treated as architecture."* A diagram showing only the three runtime/bank
expansions would implicitly bless building all that machinery before proving
the scores mean anything on real imagery. Drawing the gate makes the dominant
risk structurally impossible to miss and encodes the intended build order: the
runtime expansions are **not trusted until the real-data gate passes.**

### §4 Stage 3 is confirmatory, not a detector

Seed Stage 3 from the HDC pose / top-k views; run it **once on promotion** to
produce pose lock, the wings/nose/tail operator overlay, and identity assertion.
Rerun only on drift, ambiguity, or operator request — never per frame, or it
becomes a second bottleneck.

## Invariants preserved (from CLAUDE.md)

- One frozen encoder; `normalize_mask` bit-identical on every path.
- `SEED` / `GAMMA` / `DIM` frozen — changing any orphans the bank.
- Matching stays dot-product cheap (edge deployment requirement).
- Shape only — no color/texture/background enters the representation.
- Fidelity controlled by strict/loose thresholds on one continuous score; no
  multi-bank or kernel-variant fidelity scheme.

## Suggested build order (implied by the gate)

1. **Validation gate first** — assemble a small real-imagery set, run the
   existing pipeline on it, measure score distributions, re-tune thresholds.
   This de-risks everything downstream and may itself reshape the priorities.
2. **Multi-airframe bank** — additive, offline, low-risk; mechanically an
   extension of `build_bank.py` once a second airframe model is rendered.
3. **Tracker + temporal fusion** — the largest new subsystem; the runtime
   re-architecture. Build only after (1) confirms the per-frame scores are
   trustworthy on real data.
4. **Stage 3 alignment** — last; depends on confirmed tracks existing.

Each step is its own spec → plan → build.

## Not building anything from this document

This spec defines the target shape and order only. The terminal state of this
brainstorming session is the approved diagram + this vision doc — **not** an
implementation plan. When a specific component is picked up, it re-enters
brainstorming/writing-plans on its own.
