from pathlib import Path

import numpy as np
import pytest

from hdc_det.descriptor_ablation import DescriptorArtifact
from hdc_det.heldout_positive_eval import (
    _validate_fixed_pair,
    evaluate_fixed_artifacts,
    source_group_overlap,
    summarize_groups,
)
from hdc_det.output_safety import OutputSafetyError


def _fixed_pair() -> tuple[DescriptorArtifact, DescriptorArtifact]:
    config = {"descriptor_config": {"fill_weight": 1.0}}
    baseline = DescriptorArtifact(
        path=Path("baseline.npz"),
        descriptors=np.asarray([[1.0, 0.0]], dtype=np.float32),
        poses=np.asarray([[10.0, 20.0, 30.0]], dtype=np.float32),
        metadata={
            "memory_id": np.asarray(["base"]),
            "family": np.asarray(["render"]),
            "source_group": np.asarray(["render:base"]),
            "bound_field": np.asarray(["bound-value"]),
        },
        config=config,
    )
    candidate = DescriptorArtifact(
        path=Path("candidate.npz"),
        descriptors=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        poses=np.asarray(
            [[10.0, 20.0, 30.0], [0.0, 0.0, 0.0]], dtype=np.float32
        ),
        metadata={
            "memory_id": np.asarray(["base", "added"]),
            "family": np.asarray(["render", "real"]),
            "source_group": np.asarray(["render:base", "event:new"]),
            "bound_field": np.asarray(["bound-value", "added-value"]),
        },
        config=config,
    )
    return baseline, candidate


def test_group_summary_preserves_event_level_delta():
    rows = [
        {
            "source_group": "event-a",
            "evaluation_query_role": "diagnostic_only",
            "baseline_score": 0.7,
            "candidate_score": 0.8,
            "winner_changed": True,
        },
        {
            "source_group": "event-a",
            "evaluation_query_role": "diagnostic_only",
            "baseline_score": 0.9,
            "candidate_score": 0.9,
            "winner_changed": False,
        },
    ]
    summary = summarize_groups(rows)["event-a"]
    assert summary["query_count"] == 2
    assert summary["baseline_mean"] == pytest.approx(0.8)
    assert summary["candidate_mean"] == pytest.approx(0.85)
    assert summary["candidate_minus_baseline_mean"] == pytest.approx(0.05)
    assert summary["winner_changed_count"] == 1


def test_group_summary_never_pools_distinct_source_groups():
    rows = [
        {
            "source_group": group,
            "evaluation_query_role": "diagnostic_only",
            "baseline_score": score,
            "candidate_score": score,
            "winner_changed": False,
        }
        for group, score in (("event-a", 0.5), ("event-b", 0.9))
    ]
    summary = summarize_groups(rows)
    assert set(summary) == {"event-a", "event-b"}
    assert summary["event-a"]["baseline_mean"] == pytest.approx(0.5)
    assert summary["event-b"]["baseline_mean"] == pytest.approx(0.9)


def test_group_summary_merges_case_only_source_group_aliases():
    rows = [
        {
            "source_group": group,
            "evaluation_query_role": "diagnostic_only",
            "baseline_score": score,
            "candidate_score": score,
            "winner_changed": False,
        }
        for group, score in ((" Event_A ", 0.5), ("event_a", 0.9))
    ]
    summary = summarize_groups(rows)
    assert set(summary) == {"event_a"}
    assert summary["event_a"]["query_count"] == 2
    assert summary["event_a"]["baseline_mean"] == pytest.approx(0.7)


def test_fixed_pair_accepts_only_a_pure_added_row():
    baseline, candidate = _fixed_pair()
    assert _validate_fixed_pair(baseline, candidate).tolist() == [1]


def test_fixed_pair_rejects_retained_pose_mutation():
    baseline, candidate = _fixed_pair()
    candidate.poses[0, 2] = 31.0
    with pytest.raises(ValueError, match="baseline pose changed"):
        _validate_fixed_pair(baseline, candidate)


def test_fixed_pair_rejects_retained_bound_metadata_mutation():
    baseline, candidate = _fixed_pair()
    candidate.metadata["bound_field"][0] = "other-value"
    with pytest.raises(ValueError, match="metadata 'bound_field' changed"):
        _validate_fixed_pair(baseline, candidate)


def test_source_group_leakage_is_case_insensitive():
    assert source_group_overlap(
        {" Commons_Event_QOM ", "other"}, {"commons_event_qom"}
    ) == {"commons_event_qom"}


def test_heldout_evaluator_guards_outputs_before_reading_inputs(tmp_path):
    baseline = tmp_path / "baseline.npz"
    candidate = tmp_path / "candidate.npz"
    with pytest.raises(OutputSafetyError, match="protected immutable artifact"):
        evaluate_fixed_artifacts(
            tmp_path / "segmentation",
            baseline,
            candidate,
            report_out=baseline,
            queries_out=tmp_path / "queries.csv",
        )
