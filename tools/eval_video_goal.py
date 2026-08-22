#!/usr/bin/env python3
"""Calibrate and evaluate the practical Shahed-family video objective.

Two explicit phases prevent held-out replay scores from selecting the temporal
rule:

``calibrate``
    Reads only the declared calibration source groups and writes a hash-bound
    lock containing one threshold/persistence rule per candidate bank.

``evaluate``
    Verifies that lock and applies it to declared held-out source groups plus
    reviewed static sanity masks.  It recommends a live-bank action but never
    mutates ``data/bank.npz`` itself.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from hdc_det import paths
from hdc_det.eval_corpus import verify_frozen_corpus
from hdc_det.hdc import Bank
from hdc_det.output_safety import assert_safe_output_path
from hdc_det.video_goal import (
    SCHEMA_VERSION,
    TemporalRule,
    VideoGoalError,
    apply_label_overrides,
    load_label_overrides,
    load_report,
    persistence_grid,
    sha256_file,
    summarize_clips,
    threshold_grid,
    tune_temporal_rule,
    verify_report_binding,
    verify_report_corpus_coverage,
)


def _resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(paths.ROOT) / path
    return path.resolve()


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise VideoGoalError(f"expected a JSON object: {path}")
    return dict(payload)


def _write_json(payload: Mapping[str, Any], path: str | Path) -> Path:
    destination = assert_safe_output_path(path, role="video-goal output")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return destination


def _policy_inputs(policy_path: Path) -> tuple[dict[str, Any], Path, Path, Path]:
    policy = _load_json(policy_path)
    if int(policy.get("schema_version", -1)) != SCHEMA_VERSION:
        raise VideoGoalError("unsupported video-goal policy schema")
    corpus = _resolve(str(policy.get("corpus", "")))
    corpus_manifest = corpus / "manifest.csv"
    freeze = corpus / "freeze.json"
    labels = _resolve(str(policy.get("label_overrides", "")))
    for required in (corpus_manifest, freeze, labels):
        if not required.is_file():
            raise VideoGoalError(f"missing policy input: {required}")
    verify_frozen_corpus(corpus)
    return policy, corpus_manifest, freeze, labels


def _candidate_inputs(
    candidate: Mapping[str, Any], corpus_manifest: Path
) -> tuple[str, Path, Path, dict[str, Any], dict[str, str]]:
    candidate_id = str(candidate.get("id", "")).strip()
    if not candidate_id:
        raise VideoGoalError("candidate is missing id")
    bank_path = _resolve(str(candidate.get("bank", "")))
    report_path = _resolve(str(candidate.get("query_report", "")))
    if not bank_path.is_file() or not report_path.is_file():
        raise VideoGoalError(f"candidate {candidate_id!r} has missing artifacts")
    report = load_report(report_path)
    binding = verify_report_binding(
        report,
        report_path=report_path,
        bank_path=bank_path,
        corpus_manifest_path=corpus_manifest,
    )
    verify_report_corpus_coverage(
        report, corpus_manifest_path=corpus_manifest
    )
    return candidate_id, bank_path, report_path, report, binding


def _split_groups(policy: Mapping[str, Any], key: str) -> list[str]:
    raw = policy.get(key)
    if not isinstance(raw, list) or not raw:
        raise VideoGoalError(f"policy {key!r} must be a non-empty list")
    groups = [str(value).strip().casefold() for value in raw if str(value).strip()]
    if len(groups) != len(set(groups)):
        raise VideoGoalError(f"policy {key!r} contains duplicate groups")
    return groups


def _validate_splits(policy: Mapping[str, Any]) -> tuple[list[str], list[str], list[str]]:
    calibration = _split_groups(policy, "calibration_source_groups")
    heldout = _split_groups(policy, "heldout_source_groups")
    diagnostics = [
        str(value).strip().casefold()
        for value in policy.get("diagnostic_source_groups", [])
        if str(value).strip()
    ]
    sets = [set(calibration), set(heldout), set(diagnostics)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise VideoGoalError("calibration, held-out, and diagnostic groups overlap")
    return calibration, heldout, diagnostics


def _require_split_coverage(
    summary: Mapping[str, Any],
    *,
    declared_groups: Sequence[str],
    split_name: str,
) -> None:
    eligible = [
        row for row in summary.get("clips", []) if bool(row.get("eligible"))
    ]
    covered_groups = {
        str(row.get("source_group", "")).strip().casefold() for row in eligible
    }
    missing = set(declared_groups) - covered_groups
    if missing:
        raise VideoGoalError(
            f"{split_name} groups have no eligible clips: {sorted(missing)}"
        )
    labels = {str(row.get("label", "")).lower() for row in eligible}
    if labels != {"pos", "confuser"}:
        raise VideoGoalError(
            f"{split_name} must contain eligible positive and confuser clips"
        )


def calibrate(policy_path: str | Path, output: str | Path) -> dict[str, Any]:
    policy_path = _resolve(policy_path)
    policy, corpus_manifest, freeze, labels_path = _policy_inputs(policy_path)
    calibration_groups, heldout_groups, diagnostic_groups = _validate_splits(policy)
    overrides = load_label_overrides(labels_path)
    thresholds = threshold_grid(policy.get("threshold_grid", {}))
    persistence = persistence_grid(policy.get("persistence_grid", []))
    min_observations = int(policy.get("min_video_observations", 3))
    min_bbox_longest_side = int(policy.get("min_bbox_longest_side", 0)) or None
    min_largest_component_fraction = float(
        policy.get("min_largest_component_fraction", 0.9)
    )
    max_negative = int(
        policy.get("calibration", {}).get("max_confirmed_negative_clips", 0)
    )

    raw_candidates = policy.get("candidates")
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise VideoGoalError("policy candidates must be a non-empty list")
    locked_candidates: dict[str, Any] = {}
    for candidate in raw_candidates:
        if not isinstance(candidate, Mapping):
            raise VideoGoalError("candidate entries must be objects")
        candidate_id, bank_path, report_path, report, binding = _candidate_inputs(
            candidate, corpus_manifest
        )
        if candidate_id in locked_candidates:
            raise VideoGoalError(f"duplicate candidate id {candidate_id!r}")
        family_queries = apply_label_overrides(report["queries"], overrides)
        tuned = tune_temporal_rule(
            family_queries,
            calibration_source_groups=calibration_groups,
            thresholds=thresholds,
            persistence_rules=persistence,
            min_observations=min_observations,
            min_bbox_longest_side=min_bbox_longest_side,
            min_largest_component_fraction=(
                min_largest_component_fraction
            ),
            max_confirmed_negative_clips=max_negative,
        )
        _require_split_coverage(
            tuned["calibration"],
            declared_groups=calibration_groups,
            split_name="calibration",
        )
        locked_candidates[candidate_id] = {
            "bank_path": str(bank_path),
            "query_report_path": str(report_path),
            **binding,
            "incumbent": bool(candidate.get("incumbent", False)),
            "rule": tuned["rule"],
            "feasible_rule_found": tuned["feasible_rule_found"],
            "searched_rule_count": tuned["searched_rule_count"],
            "calibration": tuned["calibration"],
        }

    lock = {
        "schema_version": SCHEMA_VERSION,
        "kind": "shahed_family_video_calibration_lock",
        "goal_id": policy.get("goal_id"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "policy": {"path": str(policy_path), "sha256": sha256_file(policy_path)},
        "label_overrides": {
            "path": str(labels_path),
            "sha256": sha256_file(labels_path),
        },
        "corpus": {
            "manifest_path": str(corpus_manifest),
            "manifest_sha256": sha256_file(corpus_manifest),
            "freeze_path": str(freeze),
            "freeze_sha256": sha256_file(freeze),
        },
        "calibration_source_groups": calibration_groups,
        "heldout_source_groups_sealed": heldout_groups,
        "diagnostic_source_groups_sealed": diagnostic_groups,
        "min_video_observations": min_observations,
        "min_bbox_longest_side": min_bbox_longest_side,
        "min_largest_component_fraction": min_largest_component_fraction,
        "candidates": locked_candidates,
    }
    destination = _write_json(lock, output)
    print(f"locked {len(locked_candidates)} candidate rules -> {destination}")
    return lock


def _verify_lock(
    lock: Mapping[str, Any],
    *,
    policy_path: Path,
    policy: Mapping[str, Any],
    corpus_manifest: Path,
    freeze: Path,
    labels_path: Path,
) -> None:
    if lock.get("kind") != "shahed_family_video_calibration_lock":
        raise VideoGoalError("input is not a video calibration lock")
    checks = (
        (lock.get("policy", {}).get("sha256"), sha256_file(policy_path), "policy"),
        (
            lock.get("label_overrides", {}).get("sha256"),
            sha256_file(labels_path),
            "label overrides",
        ),
        (
            lock.get("corpus", {}).get("manifest_sha256"),
            sha256_file(corpus_manifest),
            "corpus manifest",
        ),
        (
            lock.get("corpus", {}).get("freeze_sha256"),
            sha256_file(freeze),
            "freeze record",
        ),
    )
    for recorded, actual, name in checks:
        if recorded != actual:
            raise VideoGoalError(f"calibration lock {name} hash mismatch")
    if lock.get("goal_id") != policy.get("goal_id"):
        raise VideoGoalError("calibration lock goal_id mismatch")


def _static_sanity(
    bank: Bank,
    rule: TemporalRule,
    policy: Mapping[str, Any],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for raw in policy.get("static_sanity", []):
        if not isinstance(raw, Mapping):
            raise VideoGoalError("static_sanity entries must be objects")
        mask_path = _resolve(str(raw.get("mask", "")))
        expected_sha = str(raw.get("mask_sha256", ""))
        if not mask_path.is_file():
            raise VideoGoalError(f"missing static sanity mask: {mask_path}")
        actual_sha = sha256_file(mask_path)
        if actual_sha != expected_sha:
            raise VideoGoalError(f"static sanity mask hash mismatch: {mask_path}")
        with Image.open(mask_path) as image:
            mask = np.asarray(image) != 0
        score = bank.score(mask)
        score = None if score is None else float(score)
        label = str(raw.get("label", "")).lower()
        if label not in {"pos", "confuser"}:
            raise VideoGoalError(f"invalid static sanity label for {mask_path}")
        hit = score is not None and score >= rule.threshold
        passed = hit == (label == "pos")
        results.append(
            {
                "id": raw.get("id"),
                "label": label,
                "object_class": raw.get("object_class"),
                "mask_path": str(mask_path),
                "mask_sha256": actual_sha,
                "score": score,
                "threshold_hit": hit,
                "passed": passed,
                "gating": bool(raw.get("gating", False)),
                "notes": raw.get("notes"),
            }
        )
    return results


def _acceptance(
    calibration: Mapping[str, Any],
    heldout: Mapping[str, Any],
    static: Sequence[Mapping[str, Any]],
    policy: Mapping[str, Any],
    *,
    calibration_feasible: bool,
) -> dict[str, Any]:
    spec = policy.get("acceptance", {})
    min_positive = int(spec.get("min_detected_positive_clips", 1))
    min_calibration_positive = int(
        spec.get("min_detected_calibration_positive_clips", 0)
    )
    min_total_positive = int(
        spec.get(
            "min_total_detected_positive_clips",
            min_positive + min_calibration_positive,
        )
    )
    max_negative = int(spec.get("max_confirmed_negative_clips", 0))
    required_any = {
        str(value).strip().casefold()
        for value in spec.get("require_any_detected_positive_source_group", [])
        if str(value).strip()
    }
    detected_groups = {
        str(value).casefold()
        for value in heldout.get("detected_positive_source_groups", [])
    }
    failed_static = [
        row for row in static if row.get("gating") and not row.get("passed")
    ]
    calibration_positive = int(
        calibration.get("detected_positive_clip_count", 0)
    )
    heldout_positive = int(heldout.get("detected_positive_clip_count", 0))
    checks = {
        "calibration_false_positive_budget": bool(calibration_feasible),
        "minimum_calibration_positive_videos": (
            calibration_positive >= min_calibration_positive
        ),
        "minimum_positive_videos": (
            heldout_positive >= min_positive
        ),
        "minimum_total_positive_videos": (
            calibration_positive + heldout_positive >= min_total_positive
        ),
        "sustained_negative_budget": (
            int(heldout.get("confirmed_negative_clip_count", 0)) <= max_negative
        ),
        "hard_positive_group": (
            not required_any or bool(required_any & detected_groups)
        ),
        "gating_static_sanity": not failed_static,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "criteria": {
            "min_detected_positive_clips": min_positive,
            "min_detected_calibration_positive_clips": (
                min_calibration_positive
            ),
            "min_total_detected_positive_clips": min_total_positive,
            "max_confirmed_negative_clips": max_negative,
            "require_any_detected_positive_source_group": sorted(required_any),
        },
        "failed_gating_static_ids": [row.get("id") for row in failed_static],
    }


def evaluate(
    policy_path: str | Path, lock_path: str | Path, output: str | Path
) -> dict[str, Any]:
    policy_path = _resolve(policy_path)
    lock_path = _resolve(lock_path)
    policy, corpus_manifest, freeze, labels_path = _policy_inputs(policy_path)
    calibration_groups, heldout_groups, diagnostic_groups = _validate_splits(policy)
    lock = _load_json(lock_path)
    _verify_lock(
        lock,
        policy_path=policy_path,
        policy=policy,
        corpus_manifest=corpus_manifest,
        freeze=freeze,
        labels_path=labels_path,
    )
    if lock.get("calibration_source_groups") != calibration_groups:
        raise VideoGoalError("calibration groups changed after lock")
    if lock.get("heldout_source_groups_sealed") != heldout_groups:
        raise VideoGoalError("held-out groups changed after lock")
    if lock.get("diagnostic_source_groups_sealed") != diagnostic_groups:
        raise VideoGoalError("diagnostic groups changed after lock")
    overrides = load_label_overrides(labels_path)
    min_observations = int(lock["min_video_observations"])
    min_bbox_longest_side = lock.get("min_bbox_longest_side")
    min_largest_component_fraction = float(
        lock.get("min_largest_component_fraction", 0.9)
    )

    candidate_results: dict[str, Any] = {}
    raw_candidates = policy.get("candidates", [])
    for candidate in raw_candidates:
        candidate_id, bank_path, report_path, report, binding = _candidate_inputs(
            candidate, corpus_manifest
        )
        locked = lock.get("candidates", {}).get(candidate_id)
        if not isinstance(locked, Mapping):
            raise VideoGoalError(f"candidate {candidate_id!r} is absent from lock")
        for key in ("bank_sha256", "report_sha256", "corpus_manifest_sha256"):
            if locked.get(key) != binding.get(key):
                raise VideoGoalError(
                    f"candidate {candidate_id!r} changed after calibration: {key}"
                )
        raw_rule = locked.get("rule", {})
        rule = TemporalRule(
            float(raw_rule["threshold"]),
            int(raw_rule["window_observations"]),
            int(raw_rule["min_hits"]),
        )
        family_queries = apply_label_overrides(report["queries"], overrides)
        heldout = summarize_clips(
            family_queries,
            rule,
            source_groups=heldout_groups,
            min_observations=min_observations,
            min_bbox_longest_side=min_bbox_longest_side,
            min_largest_component_fraction=(
                min_largest_component_fraction
            ),
        )
        _require_split_coverage(
            heldout,
            declared_groups=heldout_groups,
            split_name="held-out",
        )
        diagnostics = summarize_clips(
            family_queries,
            rule,
            source_groups=diagnostic_groups,
            min_observations=min_observations,
            min_bbox_longest_side=min_bbox_longest_side,
            min_largest_component_fraction=(
                min_largest_component_fraction
            ),
        )
        bank = Bank.load(bank_path)
        static = _static_sanity(bank, rule, policy)
        calibration_feasible = bool(locked.get("feasible_rule_found", False))
        acceptance = _acceptance(
            locked.get("calibration", {}),
            heldout,
            static,
            policy,
            calibration_feasible=calibration_feasible,
        )
        candidate_results[candidate_id] = {
            "bank_path": str(bank_path),
            "bank_sha256": binding["bank_sha256"],
            "query_report_path": str(report_path),
            "query_report_sha256": binding["report_sha256"],
            "incumbent": bool(candidate.get("incumbent", False)),
            "rule": raw_rule,
            "calibration": locked.get("calibration"),
            "calibration_feasible_rule_found": calibration_feasible,
            "heldout": heldout,
            "diagnostics": diagnostics,
            "static_sanity": static,
            "acceptance": acceptance,
        }

    accepted = [
        (candidate_id, result)
        for candidate_id, result in candidate_results.items()
        if result["acceptance"]["passed"]
    ]

    def rank(item: tuple[str, Mapping[str, Any]]) -> tuple[Any, ...]:
        _, result = item
        heldout = result["heldout"]
        return (
            int(heldout["detected_positive_clip_count"]),
            len(heldout["detected_positive_source_groups"]),
            -int(heldout["confirmed_negative_clip_count"]),
            int(bool(result.get("incumbent"))),
            float(result["rule"]["threshold"]),
        )

    winner_id: str | None = None
    winner: Mapping[str, Any] | None = None
    if accepted:
        winner_id, winner = max(accepted, key=rank)
    incumbent_ids = [
        candidate_id
        for candidate_id, result in candidate_results.items()
        if result.get("incumbent")
    ]
    if len(incumbent_ids) != 1:
        raise VideoGoalError("policy must declare exactly one incumbent candidate")
    incumbent_id = incumbent_ids[0]
    if winner_id is None:
        action = "no_promotion"
    elif winner_id == incumbent_id:
        action = "retain_live_bank"
    else:
        action = "promote_candidate"

    result = {
        "schema_version": SCHEMA_VERSION,
        "kind": "shahed_family_video_heldout_evaluation",
        "goal_id": policy.get("goal_id"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "policy": {"path": str(policy_path), "sha256": sha256_file(policy_path)},
        "calibration_lock": {
            "path": str(lock_path),
            "sha256": sha256_file(lock_path),
        },
        "corpus": lock["corpus"],
        "family_label_overrides": lock["label_overrides"],
        "split_note": policy.get("split_note"),
        "candidates": candidate_results,
        "selection": {
            "accepted_candidate_ids": [candidate_id for candidate_id, _ in accepted],
            "incumbent_candidate_id": incumbent_id,
            "winner_candidate_id": winner_id,
            "winner_bank_sha256": None if winner is None else winner["bank_sha256"],
            "action": action,
        },
    }
    destination = _write_json(result, output)
    print(f"held-out action={action} winner={winner_id} -> {destination}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    calibration = subparsers.add_parser("calibrate")
    calibration.add_argument("--policy", required=True)
    calibration.add_argument("--output", required=True)
    heldout = subparsers.add_parser("evaluate")
    heldout.add_argument("--policy", required=True)
    heldout.add_argument("--lock", required=True)
    heldout.add_argument("--output", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "calibrate":
            calibrate(args.policy, args.output)
        else:
            evaluate(args.policy, args.lock, args.output)
    except (OSError, KeyError, TypeError, ValueError, VideoGoalError) as exc:
        raise SystemExit(f"video-goal evaluation refused: {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
