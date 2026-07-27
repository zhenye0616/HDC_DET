"""Top-K SAM/HDC verification for automatic video seed selection.

The camera-compensated motion seeder proposes locations; it does not know
which proposal is the target.  This module runs the real SAM2/HDC path for
each proposal and selects the track with the strongest sustained HDC
evidence.  Target ground truth is never part of runtime selection.

The ordering is frozen from the 2026-07-21 three-real-clip ablation in
``footage/runs/auto_seed_topk_real3``.  Motion rank 1 selected the correct
track on 1/3 clips; this selector selected it on 3/3.
"""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np

from hdc_det.pipeline import segment_and_match


WINDOW = 7
MIN_HITS = 4
STRICT = 0.70
SAFE = 0.60


def support_floor(scores, *, window=WINDOW, min_hits=MIN_HITS):
    """Highest threshold sustained by ``min_hits`` in a contiguous window."""
    values = list(scores)
    windows = ([values] if len(values) < window else
               [values[i:i + window]
                for i in range(len(values) - window + 1)])
    floors = []
    for span in windows:
        finite = sorted((float(score) for score in span if score is not None),
                        reverse=True)
        if len(finite) >= min_hits:
            floors.append(finite[min_hits - 1])
    return max(floors) if floors else -1.0


def summarize_candidate(records, proposal, rank):
    """Build the ground-truth-free evidence used to compare SAM tracks."""
    sequence = [record.get("score") for record in records]
    scores = np.asarray([score for score in sequence if score is not None],
                        dtype=np.float64)
    n_records = len(records)
    summary = {
        "rank": int(rank),
        "row": int(proposal["row"]),
        "box": [int(value) for value in proposal["box"]],
        "motion_confidence": float(proposal.get("confidence", 0.0)),
        "emitted_frames": n_records,
        "valid_scores": int(scores.size),
        "valid_coverage": round(float(scores.size / max(1, n_records)), 4),
        "support_floor_4_of_7": round(support_floor(sequence), 4),
        "strict_hits": int(np.sum(scores >= STRICT)),
        "strict_rate": round(float(np.mean(scores >= STRICT)), 4)
        if scores.size else 0.0,
        "safe_hits": int(np.sum(scores >= SAFE)),
        "safe_hit_rate": round(float(np.mean(scores >= SAFE)), 4)
        if scores.size else 0.0,
        "score_p90": round(float(np.percentile(scores, 90)), 4)
        if scores.size else -1.0,
        "score_median": round(float(np.median(scores)), 4)
        if scores.size else -1.0,
    }
    summary["selector_key"] = [round(value, 4)
                               for value in selector_key(summary)]
    return summary


def selector_key(summary):
    """Frozen lexicographic candidate ordering from the real-clip ablation."""
    return (
        summary["support_floor_4_of_7"],
        summary["strict_rate"],
        summary["safe_hit_rate"],
        summary["score_p90"],
        summary["score_median"],
        summary["valid_coverage"],
        summary["motion_confidence"],
    )


def select_seed_candidate(frames, proposals, bank, predictor, *,
                          generate_lock=None):
    """Run every motion proposal through SAM/HDC and return the winning track.

    The returned dictionary contains the selected proposal, its already-run
    records, and compact evidence for every candidate.  The caller should
    render ``records`` directly; rerunning the winner would add a fourth SAM
    pass without changing the result.
    """
    if not proposals:
        raise ValueError("auto-seed selection requires at least one proposal")

    candidates = []
    lock = generate_lock if generate_lock is not None else nullcontext()
    with lock:
        for rank, proposal in enumerate(proposals, 1):
            records = segment_and_match(
                frames,
                proposal["box"],
                bank,
                predictor,
                seed_frame=proposal["row"],
            )
            candidates.append({
                "proposal": proposal,
                "records": records,
                "summary": summarize_candidate(records, proposal, rank),
            })

    selected = max(candidates, key=lambda item: selector_key(item["summary"]))
    return {
        "rank": selected["summary"]["rank"],
        "proposal": selected["proposal"],
        "records": selected["records"],
        "summary": selected["summary"],
        "candidates": [item["summary"] for item in candidates],
    }
