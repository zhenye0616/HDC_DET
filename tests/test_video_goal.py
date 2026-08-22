import csv
import json

import pytest

from hdc_det.video_goal import (
    TemporalRule,
    VideoGoalError,
    apply_label_overrides,
    enforce_runtime_rule_gate,
    load_label_overrides,
    load_runtime_rule,
    runtime_video_decision,
    summarize_clips,
    temporal_decision,
    tracked_identity_decision,
    threshold_grid,
    tune_temporal_rule,
    verify_report_binding,
    verify_report_corpus_coverage,
)


def _observations(scores):
    return [{"score": score} for score in scores]


def _query(clip, group, label, frame, score, *, primary=True):
    return {
        "clip_id": clip,
        "source_group": group,
        "label": label,
        "frame": frame,
        "score": score,
        "primary": primary,
    }


def test_temporal_decision_ignores_spikes_but_tolerates_gaps():
    rule = TemporalRule(threshold=0.5, window_observations=5, min_hits=3)
    spike = temporal_decision(_observations([0.8, 0.1, None, 0.2, 0.3]), rule)
    supported = temporal_decision(
        _observations([0.7, None, 0.6, 0.2, 0.8, 0.1]), rule
    )

    assert spike["confirmed"] is False
    assert spike["max_hits_in_window"] == 1
    assert supported["confirmed"] is True
    assert supported["first_confirmation_window"] == {
        "start_observation": 0,
        "end_observation": 4,
        "hits": 3,
    }


def test_temporal_decision_short_sequence_fails_when_support_is_impossible():
    rule = TemporalRule(threshold=0.5, window_observations=5, min_hits=3)
    result = temporal_decision(_observations([0.9, 0.8]), rule)
    assert result["confirmed"] is False
    assert result["max_hits_in_window"] == 0


def _tracked(score, verdict="MATCH_LOOSE", *, track_id=1, alive=True):
    return {
        "score": score,
        "verdict": verdict,
        "bbox": [0, 0, 10, 10] if alive else None,
        "track_alive": alive,
        "track_id": track_id,
    }


def test_tracked_identity_latches_after_consecutive_hits_through_rechecks():
    observations = [
        _tracked(0.61),
        _tracked(0.64),
        _tracked(0.70, "MATCH_STRICT"),
        _tracked(0.66),
        _tracked(0.41, "REJECT"),
        _tracked(0.30, "REJECT"),
    ]
    result = tracked_identity_decision(
        observations, TemporalRule(0.58, 7, 4)
    )

    assert result["confirmed"] is True
    assert result["confirmation_observation_index"] == 3
    assert result["confirmed_observation_indices"] == [3, 4, 5]
    assert result["post_confirmation_recheck_miss_indices"] == [4, 5]
    assert result["currently_confirmed"] is True


def test_runtime_rule_gate_preserves_locked_decision():
    decision = {
        "confirmed": True,
        "verdict": "CONFIRMED",
        "track_confirmation": {"confirmed": True, "latched": True},
    }

    result = enforce_runtime_rule_gate(decision, runtime_ready=True)

    assert result["confirmed"] is True
    assert result["confirmation_before_runtime_rule_gate"] is True
    assert result["track_confirmation"] == {
        "confirmed": True,
        "latched": True,
    }


def test_runtime_rule_gate_clears_clip_and_track_fallback_confirmation():
    decision = {
        "confirmed": True,
        "verdict": "CONFIRMED",
        "track_confirmation": {
            "confirmed": True,
            "latched": True,
            "currently_confirmed": True,
            "verdict": "TRACK_CONFIRMED",
            "confirmed_observation_indices": [3, 4],
        },
    }

    result = enforce_runtime_rule_gate(decision, runtime_ready=False)

    assert result["confirmed"] is False
    assert result["verdict"] == "RUNTIME_RULE_NOT_LOCKED"
    assert result["confirmation_before_runtime_rule_gate"] is True
    track = result["track_confirmation"]
    assert track["confirmed"] is False
    assert track["latched"] is False
    assert track["currently_confirmed"] is False
    assert track["verdict"] == "RUNTIME_RULE_NOT_LOCKED"
    assert track["confirmed_observation_indices"] == []
    assert track["confirmation_before_runtime_rule_gate"] is True


def test_tracked_identity_requires_consecutive_hits_and_same_track():
    observations = [
        _tracked(0.7),
        _tracked(0.7),
        _tracked(0.4, "REJECT"),
        _tracked(0.7),
        _tracked(0.7, track_id=2),
        _tracked(0.7, track_id=2),
    ]
    result = tracked_identity_decision(
        observations, TemporalRule(0.58, 7, 3)
    )

    assert result["confirmed"] is False
    assert result["max_consecutive_hits"] == 2


def test_tracked_identity_marks_loss_but_reacquires_same_latched_track():
    observations = [
        _tracked(0.7),
        _tracked(0.7),
        _tracked(0.7),
        _tracked(None, verdict=None, alive=False),
        _tracked(0.2, "REJECT"),
    ]
    result = tracked_identity_decision(
        observations, TemporalRule(0.58, 7, 3)
    )

    assert result["confirmed_observation_indices"] == [2, 4]
    assert result["post_confirmation_track_lost_indices"] == [3]
    assert result["currently_confirmed"] is True


def test_family_label_view_preserves_exact_type_label(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text(
        "clip_id,label,reason\n"
        "shahed238,pos,Shahed family is accepted by the MVP\n",
        encoding="utf-8",
    )
    overrides = load_label_overrides(path)
    relabeled = apply_label_overrides(
        [
            _query("shahed238", "family", "confuser", 0, 0.8),
            _query("f16", "fighter", "confuser", 0, 0.2),
        ],
        overrides,
    )
    assert relabeled[0]["label"] == "pos"
    assert relabeled[0]["exact_type_label"] == "confuser"
    assert relabeled[0]["family_label_override_reason"]
    assert relabeled[1]["label"] == "confuser"


def test_unmatched_family_override_fails_closed():
    with pytest.raises(VideoGoalError, match="matched no query"):
        apply_label_overrides(
            [_query("known", "group", "pos", 0, 0.8)],
            {"missing": {"label": "pos", "reason": "family"}},
        )


def test_clip_summary_orders_frames_and_excludes_short_diagnostics():
    queries = [
        _query("target", "heldout", "pos", 10, 0.8),
        _query("target", "heldout", "pos", 0, 0.8),
        _query("target", "heldout", "pos", 5, 0.1),
        _query("still", "heldout", "confuser", 0, 0.9),
        _query("ignored", "other", "confuser", 0, 0.9),
    ]
    summary = summarize_clips(
        queries,
        TemporalRule(0.5, 3, 2),
        source_groups=["heldout"],
        min_observations=3,
    )
    assert summary["detected_positive_clip_count"] == 1
    assert summary["negative_clip_count"] == 0
    still = next(row for row in summary["clips"] if row["clip_id"] == "still")
    assert still["eligible"] is False
    assert still["ineligible_reason"] == "insufficient_usable_observations"


def test_calibration_tunes_only_declared_groups_and_rejects_spike_rule():
    queries = []
    # Calibration positive: three repeat hits.
    for frame, score in enumerate([0.6, 0.1, 0.6, 0.1, 0.6]):
        queries.append(_query("cal-pos", "cal-pos-group", "pos", frame, score))
    # Calibration negative: one spike only.
    for frame, score in enumerate([0.7, 0.1, 0.1, 0.1, 0.1]):
        queries.append(_query("cal-neg", "cal-neg-group", "confuser", frame, score))
    # A held-out target would tempt an invalid lower threshold if consulted.
    for frame, score in enumerate([0.31] * 5):
        queries.append(_query("heldout", "sealed", "pos", frame, score))

    tuned = tune_temporal_rule(
        queries,
        calibration_source_groups=["cal-pos-group", "cal-neg-group"],
        thresholds=[0.3, 0.5],
        persistence_rules=[(5, 1), (5, 3)],
        min_observations=3,
        min_bbox_longest_side=None,
        min_largest_component_fraction=None,
        max_confirmed_negative_clips=0,
    )
    assert tuned["feasible_rule_found"] is True
    assert tuned["rule"] == {
        "threshold": 0.5,
        "window_observations": 5,
        "min_hits": 3,
    }
    assert tuned["calibration"]["requested_source_groups"] == [
        "cal-neg-group",
        "cal-pos-group",
    ]


def test_threshold_grid_is_decimal_and_inclusive():
    assert threshold_grid({"min": 0.3, "max": 0.33, "step": 0.01}) == [
        0.3,
        0.31,
        0.32,
        0.33,
    ]


def test_reusable_report_binding_rejects_changed_bank(tmp_path):
    bank = tmp_path / "bank.npz"
    corpus = tmp_path / "manifest.csv"
    report_path = tmp_path / "report.json"
    bank.write_bytes(b"bank-v1")
    corpus.write_text("manifest-v1\n", encoding="utf-8")
    from hdc_det.video_goal import sha256_file

    report = {
        "artifacts": {
            "bank": {"sha256": sha256_file(bank)},
            "corpus_manifest": {"sha256": sha256_file(corpus)},
        },
        "config": {"qualified_only": True},
        "queries": [],
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")
    verify_report_binding(
        report,
        report_path=report_path,
        bank_path=bank,
        corpus_manifest_path=corpus,
    )
    bank.write_bytes(b"bank-v2")
    with pytest.raises(VideoGoalError, match="bank hash mismatch"):
        verify_report_binding(
            report,
            report_path=report_path,
            bank_path=bank,
            corpus_manifest_path=corpus,
        )


def test_quality_miss_stays_in_timeline_instead_of_bridging_hits():
    queries = []
    for frame, (score, longest) in enumerate(
        [(0.8, 20), (0.8, 10), (0.1, 20), (0.8, 20)]
    ):
        row = _query("target", "heldout", "pos", frame, score)
        row["quality"] = {
            "bbox_longest_side": longest,
            "largest_component_fraction": 1.0,
        }
        queries.append(row)
    summary = summarize_clips(
        queries,
        TemporalRule(0.5, 3, 2),
        source_groups=["heldout"],
        min_observations=3,
        min_bbox_longest_side=16,
        min_largest_component_fraction=0.9,
    )
    clip = summary["clips"][0]
    assert clip["observation_count"] == 4
    assert clip["usable_observation_count"] == 3
    assert clip["quality_miss_observation_count"] == 1
    assert clip["confirmed"] is False


def test_runtime_short_all_hit_clip_fails_minimum_observation_gate():
    records = [
        {
            "score": 0.8,
            "bbox": [0, 0, 20, 20],
            "quality": {
                "bbox_longest_side": 20,
                "largest_component_fraction": 1.0,
            },
        }
        for _ in range(3)
    ]
    decision = runtime_video_decision(
        records,
        TemporalRule(0.5, 5, 3),
        min_video_observations=5,
        min_bbox_longest_side=16,
        min_largest_component_fraction=0.9,
    )
    assert decision["confirmation_before_eligibility_gate"] is True
    assert decision["eligible"] is False
    assert decision["confirmed"] is False
    assert decision["verdict"] == "INSUFFICIENT_EVIDENCE"


def test_runtime_track_confirmation_survives_tiny_quality_gate_and_rechecks():
    records = [
        {
            "index": index,
            "track_id": 1,
            "track_alive": True,
            "score": score,
            "verdict": verdict,
            "bbox": [0, 0, 10, 10],
            "quality": {
                "bbox_longest_side": 10,
                "largest_component_fraction": 1.0,
            },
        }
        for index, (score, verdict) in enumerate(
            [
                (0.61, "MATCH_LOOSE"),
                (0.64, "MATCH_LOOSE"),
                (0.70, "MATCH_STRICT"),
                (0.66, "MATCH_LOOSE"),
                (0.40, "REJECT"),
                (0.42, "REJECT"),
            ]
        )
    ]
    decision = runtime_video_decision(
        records,
        TemporalRule(0.58, 7, 4),
        min_video_observations=5,
        min_bbox_longest_side=16,
        min_largest_component_fraction=0.9,
    )

    # The held-out clip qualification remains conservative, while the live
    # identity state can rely on repeated evidence for the same SAM object.
    assert decision["confirmed"] is False
    assert decision["verdict"] == "INSUFFICIENT_EVIDENCE"
    track = decision["track_confirmation"]
    assert track["confirmed"] is True
    assert track["confirmation_observation_index"] == 3
    assert track["confirmed_observation_indices"] == [3, 4, 5]


def test_runtime_rule_rejects_bank_hash_mismatch(tmp_path):
    from hdc_det.video_goal import sha256_file

    bank = tmp_path / "bank.npz"
    bank.write_bytes(b"bank-v1")
    rule = tmp_path / "video_rule.json"
    rule.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "shahed_family_video_runtime_rule",
                "goal_id": "test",
                "candidate_id": "live",
                "bank_sha256": sha256_file(bank),
                "rule": {
                    "threshold": 0.5,
                    "window_observations": 5,
                    "min_hits": 3,
                },
                "min_video_observations": 5,
                "quality": {
                    "min_bbox_longest_side": 16,
                    "min_largest_component_fraction": 0.9,
                },
            }
        ),
        encoding="utf-8",
    )
    load_runtime_rule(rule, fallback_threshold=0.5, bank_path=bank)
    bank.write_bytes(b"bank-v2")
    with pytest.raises(VideoGoalError, match="bank hash mismatch"):
        load_runtime_rule(rule, fallback_threshold=0.5, bank_path=bank)


def test_report_must_exactly_cover_frozen_manifest(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "mask_path,mask_sha256,clip_id,source_group,frame,label\n"
        "masks/a.png,abc,target,event,4,pos\n",
        encoding="utf-8",
    )
    query = {
        "mask_path": "masks/a.png",
        "mask_sha256": "abc",
        "clip_id": "target",
        "source_group": "event",
        "frame": "4",
        "label": "pos",
    }
    verify_report_corpus_coverage(
        {"queries": [query]}, corpus_manifest_path=manifest
    )
    with pytest.raises(VideoGoalError, match="does not exactly cover"):
        verify_report_corpus_coverage(
            {"queries": []}, corpus_manifest_path=manifest
        )


def test_infeasible_calibration_cannot_pass_acceptance():
    from tools.eval_video_goal import _acceptance

    heldout = {
        "detected_positive_clip_count": 2,
        "confirmed_negative_clip_count": 0,
        "detected_positive_source_groups": ["cnn_salalah"],
    }
    policy = {
        "acceptance": {
            "min_detected_positive_clips": 2,
            "max_confirmed_negative_clips": 0,
            "require_any_detected_positive_source_group": ["cnn_salalah"],
        }
    }
    result = _acceptance(
        {"detected_positive_clip_count": 2},
        heldout,
        [],
        policy,
        calibration_feasible=False,
    )
    assert result["passed"] is False
    assert result["checks"]["calibration_false_positive_budget"] is False


def test_split_coverage_requires_every_declared_group_and_both_labels():
    from tools.eval_video_goal import _require_split_coverage

    summary = {
        "clips": [
            {
                "eligible": True,
                "source_group": "positive_group",
                "label": "pos",
            }
        ]
    }
    with pytest.raises(VideoGoalError, match="no eligible clips"):
        _require_split_coverage(
            summary,
            declared_groups=["positive_group", "negative_group"],
            split_name="held-out",
        )
