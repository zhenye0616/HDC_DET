"""Evaluation-only scoring for reviewed Commons held-out positive masks.

The evaluator reads immutable descriptor artifacts and review-only masks. It
has no bank/source-manifest writer, performs no threshold selection, and
refuses any held-out source-group overlap with real/drawing memories.
"""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from hdc_det.descriptor_ablation import (
    canonical_source_group_id,
    DescriptorArtifact,
    load_descriptor_artifact,
    validated_memory_source_groups,
)
from hdc_det.output_safety import assert_safe_output_paths
from hdc_det.positive_staging import sha256_file
from hdc_det.shape_descriptor import DescriptorConfig, describe_mask


SCHEMA_VERSION = 1
QUERY_FIELDS = (
    "asset_id",
    "source_group",
    "review_status",
    "evaluation_query_role",
    "mask_path",
    "mask_sha256",
    "baseline_score",
    "baseline_winner_memory_id",
    "baseline_winner_family",
    "candidate_score",
    "candidate_winner_memory_id",
    "candidate_winner_family",
    "candidate_minus_baseline",
    "winner_changed",
    "best_added_memory_score",
    "best_added_memory_id",
    "added_memory_margin_to_candidate_max",
)


def _artifact_snapshot(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _load_reviewed_queries(segmentation_root: Path) -> tuple[dict[str, Any], list[dict[str, str]]]:
    run_path = segmentation_root / "run.json"
    manifest_path = segmentation_root / "manifest.csv"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("staging_mode") != "heldout_eval":
        raise ValueError("segmentation artifact is not explicit heldout_eval mode")
    if run.get("selected_reserved_split") != "held_out":
        raise ValueError("segmentation artifact did not select held_out rows")
    if run.get("bank_inclusion_authorized") is not False:
        raise ValueError("held-out evaluation masks cannot authorize bank inclusion")
    if run.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("held-out segmentation manifest hash mismatch")
    source_root = Path(str(run["source_root"])).resolve()
    rows: list[dict[str, str]] = []
    group_roles: dict[str, set[str]] = {}
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        for line, row in enumerate(csv.DictReader(handle), start=2):
            location = f"{manifest_path}:{line}"
            if row.get("staging_mode") != "heldout_eval":
                raise ValueError(f"{location}: row is not heldout_eval")
            if row.get("reserved_split") != "held_out":
                raise ValueError(f"{location}: row is not held_out")
            if row.get("bank_inclusion_authorized") != "false":
                raise ValueError(f"{location}: bank authorization must be false")
            role = row.get("evaluation_query_role", "")
            if role not in {"accepted_clean", "diagnostic_only", "rejected"}:
                raise ValueError(f"{location}: invalid evaluation_query_role")
            source_path = source_root / row["source_path"]
            mask_path = segmentation_root / row["mask_path"]
            if sha256_file(source_path) != row["source_sha256"]:
                raise ValueError(f"{location}: source hash mismatch")
            if sha256_file(mask_path) != row["mask_sha256"]:
                raise ValueError(f"{location}: mask hash mismatch")
            group = canonical_source_group_id(row["source_group"])
            if not group:
                raise ValueError(f"{location}: empty source_group")
            group_roles.setdefault(group, set()).add(role)
            rows.append(dict(row))
    if not rows:
        raise ValueError("held-out segmentation manifest is empty")
    crossed = {group: roles for group, roles in group_roles.items() if len(roles) != 1}
    if crossed:
        raise ValueError(f"held-out source groups cross evaluation roles: {crossed}")
    return run, rows


def _validate_fixed_pair(
    baseline: DescriptorArtifact,
    candidate: DescriptorArtifact,
) -> np.ndarray:
    if baseline.config["descriptor_config"] != candidate.config["descriptor_config"]:
        raise ValueError("fixed artifacts use different descriptor configs")
    baseline_ids = [str(value) for value in baseline.metadata["memory_id"]]
    candidate_ids = [str(value) for value in candidate.metadata["memory_id"]]
    baseline_id_set = set(baseline_ids)
    if len(baseline_id_set) != len(baseline_ids) or len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("fixed artifact memory IDs must be unique")
    if set(baseline.metadata) != set(candidate.metadata):
        raise ValueError("fixed artifacts bind different metadata fields")
    candidate_index = {memory_id: index for index, memory_id in enumerate(candidate_ids)}
    missing = baseline_id_set - set(candidate_index)
    if missing:
        raise ValueError("candidate artifact does not preserve every baseline memory")
    for baseline_index, memory_id in enumerate(baseline_ids):
        other = candidate_index[memory_id]
        if not np.array_equal(
            baseline.descriptors[baseline_index], candidate.descriptors[other]
        ):
            raise ValueError(f"baseline memory changed in candidate artifact: {memory_id}")
        if not np.array_equal(baseline.poses[baseline_index], candidate.poses[other]):
            raise ValueError(
                f"baseline pose changed in candidate artifact: {memory_id}"
            )
        for field in sorted(baseline.metadata):
            if not np.array_equal(
                np.asarray(baseline.metadata[field][baseline_index]),
                np.asarray(candidate.metadata[field][other]),
            ):
                raise ValueError(
                    f"baseline metadata {field!r} changed in candidate artifact: "
                    f"{memory_id}"
                )
    added = np.asarray(
        [index for index, memory_id in enumerate(candidate_ids) if memory_id not in baseline_id_set],
        dtype=np.int64,
    )
    if added.size == 0:
        raise ValueError("candidate artifact has no added memories")
    return added


def source_group_overlap(
    left: Sequence[Any] | set[Any],
    right: Sequence[Any] | set[Any],
) -> set[str]:
    """Return case-insensitive, whitespace-normalized source-group overlap."""

    left_ids = {canonical_source_group_id(value) for value in left}
    right_ids = {canonical_source_group_id(value) for value in right}
    left_ids.discard("")
    right_ids.discard("")
    return left_ids & right_ids


def summarize_groups(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        group = canonical_source_group_id(row["source_group"])
        if not group:
            raise ValueError("summary rows require non-empty source_group")
        groups.setdefault(group, []).append(row)
    summary: dict[str, dict[str, Any]] = {}
    for group, members in sorted(groups.items()):
        baseline = np.asarray([float(row["baseline_score"]) for row in members])
        candidate = np.asarray([float(row["candidate_score"]) for row in members])
        delta = candidate - baseline
        roles = sorted({str(row["evaluation_query_role"]) for row in members})
        summary[group] = {
            "query_count": len(members),
            "evaluation_query_roles": roles,
            "baseline_mean": float(baseline.mean()),
            "baseline_min": float(baseline.min()),
            "baseline_max": float(baseline.max()),
            "candidate_mean": float(candidate.mean()),
            "candidate_min": float(candidate.min()),
            "candidate_max": float(candidate.max()),
            "candidate_minus_baseline_mean": float(delta.mean()),
            "candidate_minus_baseline_min": float(delta.min()),
            "candidate_minus_baseline_max": float(delta.max()),
            "winner_changed_count": sum(bool(row["winner_changed"]) for row in members),
        }
    return summary


def evaluate_fixed_artifacts(
    segmentation_root: Path | str,
    baseline_path: Path | str,
    candidate_path: Path | str,
    *,
    report_out: Path | str,
    queries_out: Path | str,
) -> tuple[Path, Path]:
    segmentation_root = Path(segmentation_root).resolve()
    baseline_path = Path(baseline_path).resolve()
    candidate_path = Path(candidate_path).resolve()
    report_out, queries_out = assert_safe_output_paths(
        (report_out, queries_out),
        role="held-out positive evaluation",
        protected_artifacts=(baseline_path, candidate_path),
    )
    if report_out.exists() or queries_out.exists():
        raise RuntimeError("evaluation outputs already exist; remove explicitly before rerun")
    before = {
        "baseline": _artifact_snapshot(baseline_path),
        "candidate": _artifact_snapshot(candidate_path),
    }
    run, manifest_rows = _load_reviewed_queries(segmentation_root)
    baseline = load_descriptor_artifact(baseline_path)
    candidate = load_descriptor_artifact(candidate_path)
    added_indices = _validate_fixed_pair(baseline, candidate)

    eval_groups = {row["source_group"] for row in manifest_rows}
    if any(not canonical_source_group_id(group) for group in eval_groups):
        raise ValueError("held-out evaluation source groups cannot be empty")
    baseline_memory_groups = validated_memory_source_groups(baseline)
    candidate_memory_groups = validated_memory_source_groups(candidate)
    baseline_overlap = source_group_overlap(eval_groups, baseline_memory_groups)
    candidate_overlap = source_group_overlap(eval_groups, candidate_memory_groups)
    if baseline_overlap or candidate_overlap:
        raise ValueError(
            f"held-out source-group leakage: baseline={sorted(baseline_overlap)}, "
            f"candidate={sorted(candidate_overlap)}"
        )

    descriptor_config = DescriptorConfig(**baseline.config["descriptor_config"])
    scored_rows: list[dict[str, Any]] = []
    rejected_count = 0
    for row in manifest_rows:
        if row["evaluation_query_role"] == "rejected":
            rejected_count += 1
            continue
        mask = np.asarray(
            Image.open(segmentation_root / row["mask_path"]).convert("L")
        ) > 0
        descriptor = describe_mask(mask, descriptor_config)
        if descriptor is None:
            raise ValueError(f"empty reviewed query mask: {row['asset_id']}")
        baseline_scores = baseline.descriptors @ descriptor
        candidate_scores = candidate.descriptors @ descriptor
        baseline_winner = int(np.argmax(baseline_scores))
        candidate_winner = int(np.argmax(candidate_scores))
        local_added = int(np.argmax(candidate_scores[added_indices]))
        added_winner = int(added_indices[local_added])
        baseline_score = float(baseline_scores[baseline_winner])
        candidate_score = float(candidate_scores[candidate_winner])
        added_score = float(candidate_scores[added_winner])
        scored_rows.append({
            "asset_id": row["asset_id"],
            "source_group": row["source_group"],
            "review_status": row["review_status"],
            "evaluation_query_role": row["evaluation_query_role"],
            "mask_path": row["mask_path"],
            "mask_sha256": row["mask_sha256"],
            "baseline_score": baseline_score,
            "baseline_winner_memory_id": str(baseline.metadata["memory_id"][baseline_winner]),
            "baseline_winner_family": str(baseline.metadata["family"][baseline_winner]),
            "candidate_score": candidate_score,
            "candidate_winner_memory_id": str(candidate.metadata["memory_id"][candidate_winner]),
            "candidate_winner_family": str(candidate.metadata["family"][candidate_winner]),
            "candidate_minus_baseline": candidate_score - baseline_score,
            "winner_changed": (
                str(candidate.metadata["memory_id"][candidate_winner])
                != str(baseline.metadata["memory_id"][baseline_winner])
            ),
            "best_added_memory_score": added_score,
            "best_added_memory_id": str(candidate.metadata["memory_id"][added_winner]),
            "added_memory_margin_to_candidate_max": added_score - candidate_score,
        })

    report_out.parent.mkdir(parents=True, exist_ok=True)
    queries_out.parent.mkdir(parents=True, exist_ok=True)
    with queries_out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=QUERY_FIELDS)
        writer.writeheader()
        writer.writerows(scored_rows)
    role_counts = Counter(row["evaluation_query_role"] for row in scored_rows)
    report = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "commons_heldout_positive_fixed_artifact_comparison",
        "evaluation_only": True,
        "bank_inclusion_authorized": False,
        "frozen_corpus_accessed": False,
        "tuning_performed": False,
        "decision_threshold": None,
        "score_definition": "max cosine over fixed fill-only descriptor memories",
        "descriptor_config": baseline.config["descriptor_config"],
        "segmentation": {
            "root": str(segmentation_root),
            "run_sha256": sha256_file(segmentation_root / "run.json"),
            "manifest_sha256": run["manifest_sha256"],
            "source_groups": sorted(eval_groups),
        },
        "fixed_artifacts_before": before,
        "leakage_check": {
            "status": "passed",
            "evaluation_source_groups": sorted(eval_groups),
            "baseline_memory_source_groups": sorted(baseline_memory_groups),
            "candidate_memory_source_groups": sorted(candidate_memory_groups),
            "overlap": [],
        },
        "population": {
            "manifest_query_count": len(manifest_rows),
            "scored_query_count": len(scored_rows),
            "rejected_unscored_count": rejected_count,
            "role_counts": dict(sorted(role_counts.items())),
            "clean_accepted_count": role_counts.get("accepted_clean", 0),
            "diagnostic_count": role_counts.get("diagnostic_only", 0),
        },
        "candidate_addition": {
            "added_memory_count": int(added_indices.size),
            "added_memory_ids": [
                str(candidate.metadata["memory_id"][index]) for index in added_indices
            ],
            "changed_query_winner_count": sum(bool(row["winner_changed"]) for row in scored_rows),
            "positive_score_improvement_count": sum(
                float(row["candidate_minus_baseline"]) > 0 for row in scored_rows
            ),
        },
        "per_source_group": summarize_groups(scored_rows),
        "queries_csv": {
            "path": str(queries_out),
            "sha256": sha256_file(queries_out),
        },
    }
    report_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    after = {
        "baseline": _artifact_snapshot(baseline_path),
        "candidate": _artifact_snapshot(candidate_path),
    }
    if after != before:
        raise RuntimeError("a fixed descriptor artifact changed during evaluation")
    return report_out, queries_out


__all__ = ["evaluate_fixed_artifacts", "source_group_overlap", "summarize_groups"]
