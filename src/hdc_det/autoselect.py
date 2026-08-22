"""Bounded Top-K SAM/HDC verification for automatic video seed selection.

The camera-compensated motion seeder proposes locations; it does not know
which proposal is the target.  This module runs the real SAM2/HDC path for
each proposal and selects the track with the strongest sustained HDC
evidence.  Target ground truth is never part of runtime selection.

Each proposal is evaluated only on a short forward preview. The winning box
must then be propagated over the complete clip by the caller; preview records
are never a final track. The ordering is based on the 2026-07-21 three-real-
clip ablation in ``footage/runs/auto_seed_topk_real3``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import nullcontext

import numpy as np

from hdc_det.pipeline import segment_and_match


WINDOW = 7
MIN_HITS = 4
STRICT = 0.70
SAFE = 0.60


def _value(source, *names, default=None):
    if source is None:
        return default
    for name in names:
        if isinstance(source, Mapping) and name in source:
            return source[name]
        if hasattr(source, name):
            return getattr(source, name)
    return default


def resolve_selection_policy(rule=None, policy=None):
    """Resolve preview/qualification settings for one auto-seed decision.

    ``rule`` may be a :class:`video_goal.TemporalRule` (duck-typed here to
    keep this module independent). A mapping/object ``policy`` can override
    its fields. Candidate inference is always capped at seven forward frames.
    """
    window = _value(
        policy,
        "window_observations",
        "window",
        default=_value(rule, "window_observations", default=WINDOW),
    )
    min_hits = _value(
        policy,
        "min_hits",
        default=_value(rule, "min_hits", default=MIN_HITS),
    )
    safe = _value(
        policy,
        "safe_threshold",
        "threshold",
        default=_value(rule, "threshold", default=SAFE),
    )
    strict = _value(policy, "strict_threshold", default=STRICT)
    preview_frames = _value(policy, "preview_frames", default=WINDOW)
    min_bbox_longest_side = _value(
        policy, "min_bbox_longest_side", default=0
    )
    min_largest_component_fraction = _value(
        policy, "min_largest_component_fraction", default=0.0
    )
    try:
        window = int(window)
        min_hits = int(min_hits)
        preview_frames = min(WINDOW, int(preview_frames))
        safe = float(safe)
        strict = float(strict)
        min_bbox_longest_side = int(min_bbox_longest_side)
        min_largest_component_fraction = float(
            min_largest_component_fraction
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid auto-seed selection policy") from exc
    if window < 1 or min_hits < 1 or preview_frames < 1:
        raise ValueError("auto-seed windows and hit counts must be positive")
    if min_hits > window:
        raise ValueError("auto-seed min_hits cannot exceed its window")
    if not math.isfinite(safe) or not math.isfinite(strict):
        raise ValueError("auto-seed thresholds must be finite")
    if min_bbox_longest_side < 0:
        raise ValueError("auto-seed minimum bbox side cannot be negative")
    if not 0.0 <= min_largest_component_fraction <= 1.0:
        raise ValueError("auto-seed component fraction must be in [0, 1]")
    return {
        "preview_frames": preview_frames,
        "window_observations": window,
        "min_hits": min_hits,
        "safe_threshold": safe,
        "strict_threshold": strict,
        "min_bbox_longest_side": min_bbox_longest_side,
        "min_largest_component_fraction": min_largest_component_fraction,
    }


def support_floor(scores, *, window=WINDOW, min_hits=MIN_HITS):
    """Highest threshold sustained by ``min_hits`` in a contiguous window."""
    values = list(scores)
    windows = ([values] if len(values) < window else
               [values[i:i + window]
                for i in range(len(values) - window + 1)])
    floors = []
    for span in windows:
        finite = sorted(
            (
                float(score)
                for score in span
                if score is not None and math.isfinite(float(score))
            ),
            reverse=True,
        )
        if len(finite) >= min_hits:
            floors.append(finite[min_hits - 1])
    return max(floors) if floors else -1.0


def summarize_candidate(records, proposal, rank, *, policy=None):
    """Build the ground-truth-free evidence used to compare SAM tracks."""
    policy = resolve_selection_policy(policy=policy)
    min_side = policy["min_bbox_longest_side"]
    min_fraction = policy["min_largest_component_fraction"]

    def qualified_score(record):
        score = record.get("score")
        if score is None:
            return None
        quality = record.get("quality")
        bbox = record.get("bbox")
        if isinstance(quality, Mapping):
            longest = quality.get("bbox_longest_side", -1)
            fraction = quality.get("largest_component_fraction", -1)
        else:
            longest = (
                max(float(bbox[2]), float(bbox[3]))
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4
                else -1
            )
            fraction = 1.0 if min_fraction <= 0 else -1.0
        try:
            if (
                (min_side > 0 and float(longest) < min_side)
                or (
                    min_fraction > 0
                    and float(fraction) < min_fraction
                )
            ):
                return None
        except (TypeError, ValueError):
            return None
        return score

    sequence = [qualified_score(record) for record in records]
    scores = np.asarray(
        [
            score
            for score in sequence
            if score is not None and math.isfinite(float(score))
        ],
        dtype=np.float64,
    )
    n_records = len(records)
    floor = support_floor(
        sequence,
        window=policy["window_observations"],
        min_hits=policy["min_hits"],
    )
    strict = policy["strict_threshold"]
    safe = policy["safe_threshold"]
    summary = {
        "rank": int(rank),
        "row": int(proposal["row"]),
        "box": [int(value) for value in proposal["box"]],
        "motion_confidence": float(proposal.get("confidence", 0.0)),
        "emitted_frames": n_records,
        "preview_source_indices": [int(record["index"]) for record in records],
        "valid_scores": int(scores.size),
        "quality_miss_frames": int(n_records - scores.size),
        "valid_coverage": round(float(scores.size / max(1, n_records)), 4),
        "support_floor": round(floor, 4),
        # Compatibility metric for existing diagnostics. Candidate selection
        # itself uses the active policy's generic support_floor above.
        "support_floor_4_of_7": round(support_floor(sequence), 4),
        "strict_hits": int(np.sum(scores >= strict)),
        "strict_rate": round(float(np.mean(scores >= strict)), 4)
        if scores.size else 0.0,
        "safe_hits": int(np.sum(scores >= safe)),
        "safe_hit_rate": round(float(np.mean(scores >= safe)), 4)
        if scores.size else 0.0,
        "score_p90": round(float(np.percentile(scores, 90)), 4)
        if scores.size else -1.0,
        "score_median": round(float(np.median(scores)), 4)
        if scores.size else -1.0,
        "selection_policy": dict(policy),
        "qualified": bool(floor >= safe),
    }
    summary["selector_key"] = [round(value, 4)
                               for value in selector_key(summary)]
    return summary


def selector_key(summary):
    """Frozen lexicographic candidate ordering from the real-clip ablation."""
    return (
        summary.get("support_floor",
                    summary.get("support_floor_4_of_7", -1.0)),
        summary["strict_rate"],
        summary["safe_hit_rate"],
        summary["score_p90"],
        summary["score_median"],
        summary["valid_coverage"],
        summary["motion_confidence"],
    )


def select_seed_candidate(frames, proposals, bank, predictor, *,
                          generate_lock=None, on_frame=None, rule=None,
                          policy=None):
    """Preview every proposal and return a winner or explicit abstention.

    At most seven forward frames are evaluated per proposal. A winner has
    ``records=None`` and ``requires_full_run=True``: the caller must run its
    original row/box over the full source clip. ``preview_records`` are exposed
    only for audit/debugging. No candidate meeting the configured support floor
    returns ``selected=False`` and must not trigger a full propagation.
    """
    if not proposals:
        raise ValueError("auto-seed selection requires at least one proposal")
    if not frames:
        raise ValueError("auto-seed selection requires frames")
    if on_frame is not None:
        raise ValueError(
            "candidate previews are not final output and cannot stream"
        )
    resolved_policy = resolve_selection_policy(rule=rule, policy=policy)

    candidates = []
    lock = generate_lock if generate_lock is not None else nullcontext()
    with lock:
        for rank, proposal in enumerate(proposals, 1):
            try:
                row = int(proposal["row"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("auto-seed proposal has an invalid row") from exc
            if not 0 <= row < len(frames):
                raise ValueError(
                    f"auto-seed proposal row {row} is outside the clip"
                )
            preview = frames[row : row + resolved_policy["preview_frames"]]
            records = segment_and_match(
                preview, proposal["box"], bank, predictor, seed_frame=0
            )
            summary = summarize_candidate(
                records, proposal, rank, policy=resolved_policy
            )
            candidates.append({
                "proposal": proposal,
                "preview_records": records,
                "summary": summary,
            })

    best = max(candidates, key=lambda item: selector_key(item["summary"]))
    summaries = [item["summary"] for item in candidates]
    if not best["summary"]["qualified"]:
        return {
            "selected": False,
            "abstained": True,
            "reason": "no_candidate_met_safe_support",
            "rank": None,
            "proposal": None,
            "records": None,
            "preview_records": [],
            "summary": None,
            "best_candidate": best["summary"],
            "candidates": summaries,
            "requires_full_run": False,
            "selection_policy": dict(resolved_policy),
        }
    return {
        "selected": True,
        "abstained": False,
        "reason": None,
        "rank": best["summary"]["rank"],
        "proposal": best["proposal"],
        "records": None,
        "preview_records": best["preview_records"],
        "summary": best["summary"],
        "best_candidate": best["summary"],
        "candidates": summaries,
        "requires_full_run": True,
        "selection_policy": dict(resolved_policy),
    }
