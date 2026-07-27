"""Diagnostic-only weight sweeps for boundary-descriptor feature groups.

The boundary descriptor is a concatenation of independently normalized
distance, orientation, and fill groups.  Its cosine is therefore a weighted
sum of three group cosines.  This module exploits that identity: it computes
the three query-by-memory similarity matrices once, then evaluates a compact
deterministic simplex grid without rebuilding descriptor artifacts.

The sweep never promotes a weight or changes runtime state.  It reports fixed
weight results as descriptive same-corpus diagnostics and separately produces
leave-one-source-group-out predictions.  For each held-out group, both weight
and 5%-FPR threshold are selected using only the other source groups.
"""

from __future__ import annotations

import csv
import json
import os
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image

from hdc_det.bank_evaluator import roc_auc
from hdc_det.descriptor_ablation import (
    ARTIFACT_TYPE,
    DescriptorArtifact,
    canonical_source_group_id,
    load_descriptor_artifact,
    validated_corpus_source_groups,
    validated_memory_source_groups,
)
from hdc_det.eval_corpus import sha256_file, verify_frozen_corpus
from hdc_det.mask_quality import QualityConfig, analyze_mask
from hdc_det.output_safety import assert_safe_output_paths
from hdc_det.shape_descriptor import CANON, DescriptorConfig, describe_mask


SCHEMA_VERSION = 2
SWEEP_ARTIFACT_TYPE = "shahed136_boundary_descriptor_weight_sweep"
GROUP_NAMES = ("distance", "orientation", "fill")
GROUP_SLICES = {
    "distance": slice(0, CANON * CANON),
    "orientation": slice(CANON * CANON, 3 * CANON * CANON),
    "fill": slice(3 * CANON * CANON, 4 * CANON * CANON),
}
OOF_FIELDS = (
    "sample_id",
    "mask_path",
    "mask_sha256",
    "clip_id",
    "source_id",
    "source_group",
    "label",
    "quality_qualified",
    "selected_weight_id",
    "distance_weight",
    "orientation_weight",
    "fill_weight",
    "score",
    "train_threshold_at_5pct_fpr",
    "predicted_positive",
    "train_qualified_auc",
    "train_qualified_recall_at_5pct_fpr",
    "train_source_groups_json",
)


@dataclass(frozen=True, order=True)
class GroupWeights:
    distance: float
    orientation: float
    fill: float

    def __post_init__(self) -> None:
        values = (self.distance, self.orientation, self.fill)
        if not all(np.isfinite(values)) or any(value < 0 for value in values):
            raise ValueError("group weights must be finite and non-negative")
        if not np.isclose(sum(values), 1.0, atol=1e-9):
            raise ValueError("group weights must sum to one")

    @property
    def identifier(self) -> str:
        return (
            f"d{self.distance:.6f}_o{self.orientation:.6f}_"
            f"f{self.fill:.6f}"
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "distance": float(self.distance),
            "orientation": float(self.orientation),
            "fill": float(self.fill),
        }


def deterministic_weight_grid(
    step: float = 0.25,
    *,
    include: Iterable[GroupWeights] = (),
) -> tuple[GroupWeights, ...]:
    """Return a stable simplex grid plus explicitly requested controls.

    ``step`` must be the reciprocal of an integer from 2 through 10.  This
    bounds the default diagnostic to 15 fixed points (plus controls) and the
    finest supported diagnostic to 66 points.
    """

    step = float(step)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("grid step must be finite and positive")
    denominator = int(round(1.0 / step))
    if denominator < 2 or denominator > 10 or not np.isclose(
        step * denominator, 1.0, atol=1e-9
    ):
        raise ValueError(
            "grid step must be 1/n for an integer n from 2 through 10"
        )
    weights = {
        GroupWeights(i / denominator, j / denominator, (denominator - i - j) / denominator)
        for i in range(denominator + 1)
        for j in range(denominator - i + 1)
    }
    weights.update(include)
    # Fill-only is a required control even if future callers change grid rules.
    weights.add(GroupWeights(0.0, 0.0, 1.0))
    return tuple(sorted(weights))


def _stable_json(value: Any, *, indent: int | None = None) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=None if indent is not None else (",", ":"),
        indent=indent,
        ensure_ascii=True,
        allow_nan=False,
    )


def _temporary(path: Path) -> Path:
    return path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")


def _new_outputs(*paths: Path, inputs: Iterable[Path] = ()) -> None:
    if len(paths) != len(set(paths)):
        raise ValueError("weight-sweep output paths must be distinct")
    input_paths = tuple(path.resolve() for path in inputs)
    assert_safe_output_paths(
        paths,
        role="descriptor weight-sweep output",
        protected_artifacts=input_paths,
    )
    collisions = set(paths) & set(input_paths)
    if collisions:
        raise ValueError(
            "weight-sweep output collides with input: "
            + ", ".join(str(path) for path in sorted(collisions))
        )
    existing = [path for path in paths if path.exists()]
    if existing:
        raise FileExistsError(
            "weight sweep never overwrites outputs: "
            + ", ".join(str(path) for path in existing)
        )


def _load_mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if "A" in image.getbands():
            values = np.asarray(image.getchannel("A"))
        else:
            values = np.asarray(image.convert("L"))
    return values != 0


def _base_weights(config: DescriptorConfig) -> dict[str, float]:
    distance, orientation, fill = config.weights
    return {
        "distance": distance,
        "orientation": orientation,
        "fill": fill,
    }


def extract_unweighted_groups(
    descriptors: np.ndarray,
    config: DescriptorConfig,
) -> dict[str, np.ndarray]:
    """Recover unit group vectors from a positive-weight descriptor artifact."""

    vectors = np.asarray(descriptors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] != 4 * CANON * CANON:
        raise ValueError("descriptor matrix has an unsupported shape")
    base = _base_weights(config)
    zero = [name for name, weight in base.items() if weight <= 0]
    if zero:
        raise ValueError(
            "cannot recover omitted descriptor groups from this artifact: "
            + ", ".join(zero)
        )
    groups: dict[str, np.ndarray] = {}
    for name in GROUP_NAMES:
        values = vectors[:, GROUP_SLICES[name]] / np.float32(np.sqrt(base[name]))
        norms = np.linalg.norm(values, axis=1)
        if not np.allclose(norms, 1.0, atol=3e-5):
            raise ValueError(f"stored {name} descriptor group is not unit normalized")
        groups[name] = np.ascontiguousarray(values, dtype=np.float32)
    return groups


def _query_groups(
    corpus_root: Path,
    rows: Sequence[Mapping[str, str]],
    config: DescriptorConfig,
    quality_config: QualityConfig,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    weighted: list[np.ndarray] = []
    query_rows: list[dict[str, Any]] = []
    for row in rows:
        mask = _load_mask((corpus_root / row["mask_path"]).resolve())
        descriptor = describe_mask(mask, config)
        if descriptor is None:
            raise ValueError(
                f"frozen corpus contains an empty mask: {row['mask_path']}"
            )
        weighted.append(descriptor)
        quality = analyze_mask(mask, quality_config)
        query_rows.append({
            **dict(row),
            "quality_qualified": bool(quality["qualified"]),
        })
    return extract_unweighted_groups(np.stack(weighted), config), query_rows


def compute_group_similarities(
    memory_groups: Mapping[str, np.ndarray],
    query_groups: Mapping[str, np.ndarray],
    *,
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    """Compute exact group cosines using deterministic query batches."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    query_count = len(query_groups[GROUP_NAMES[0]])
    memory_count = len(memory_groups[GROUP_NAMES[0]])
    output = {
        name: np.empty((query_count, memory_count), dtype=np.float32)
        for name in GROUP_NAMES
    }
    for name in GROUP_NAMES:
        queries = np.asarray(query_groups[name], dtype=np.float32)
        memories = np.asarray(memory_groups[name], dtype=np.float32)
        if len(queries) != query_count or len(memories) != memory_count:
            raise ValueError("descriptor group row counts do not align")
        if queries.shape[1] != memories.shape[1]:
            raise ValueError(f"{name} query/memory dimensions do not align")
        for start in range(0, query_count, batch_size):
            stop = min(start + batch_size, query_count)
            output[name][start:stop] = queries[start:stop] @ memories.T
    return output


def max_scores_for_weights(
    similarities: Mapping[str, np.ndarray],
    weights: Sequence[GroupWeights],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(weight, query)`` max scores and winning memory indices."""

    shape = np.asarray(similarities["distance"]).shape
    if len(shape) != 2 or any(np.asarray(similarities[name]).shape != shape for name in GROUP_NAMES):
        raise ValueError("group similarity matrices must share one 2-D shape")
    scores = np.empty((len(weights), shape[0]), dtype=np.float32)
    winners = np.empty((len(weights), shape[0]), dtype=np.int32)
    for index, weight in enumerate(weights):
        combined = (
            np.float32(weight.distance) * similarities["distance"]
            + np.float32(weight.orientation) * similarities["orientation"]
            + np.float32(weight.fill) * similarities["fill"]
        )
        winners[index] = np.argmax(combined, axis=1)
        scores[index] = np.max(combined, axis=1)
    return scores, winners


def _operating_point(
    labels: Sequence[str],
    scores: Sequence[float],
    target_fpr: float = 0.05,
) -> dict[str, Any]:
    values = np.asarray(scores, dtype=np.float64)
    if len(values) != len(labels) or not len(values):
        raise ValueError("labels and scores must be non-empty and aligned")
    candidates = [np.nextafter(float(np.max(values)), np.inf), *sorted(set(values))]
    best: dict[str, Any] | None = None
    for threshold in candidates:
        predicted = values >= threshold
        positive = np.asarray([label == "pos" for label in labels])
        negative = np.asarray([label == "confuser" for label in labels])
        tp = int(np.count_nonzero(predicted & positive))
        fp = int(np.count_nonzero(predicted & negative))
        positive_count = int(np.count_nonzero(positive))
        negative_count = int(np.count_nonzero(negative))
        if not positive_count or not negative_count:
            return {"available": False, "reason": "training split lacks a class"}
        recall = tp / positive_count
        fpr = fp / negative_count
        if fpr <= target_fpr + 1e-12:
            candidate = {
                "available": True,
                "target_fpr": target_fpr,
                "threshold": float(threshold),
                "recall": float(recall),
                "false_positive_rate": float(fpr),
                "tp": tp,
                "fp": fp,
                "positive_count": positive_count,
                "negative_count": negative_count,
            }
            if best is None or (recall, -fpr, -float(threshold)) > (
                best["recall"], -best["false_positive_rate"], -best["threshold"]
            ):
                best = candidate
    assert best is not None
    return best


def _weight_metrics(
    rows: Sequence[Mapping[str, Any]],
    scores: np.ndarray,
) -> dict[str, Any]:
    labels = [str(row["label"]) for row in rows]
    values = [float(value) for value in scores]
    return {
        "count": len(rows),
        "label_counts": {
            label: sum(value == label for value in labels)
            for label in ("pos", "confuser")
        },
        "auc": roc_auc(labels, values),
        "recall_at_5pct_fpr": _operating_point(labels, values, 0.05),
    }


def _fixed_results(
    rows: Sequence[Mapping[str, Any]],
    scores: np.ndarray,
    weights: Sequence[GroupWeights],
) -> list[dict[str, Any]]:
    qualified = np.asarray([bool(row["quality_qualified"]) for row in rows])
    qualified_rows = [row for row in rows if row["quality_qualified"]]
    results = []
    for index, weight in enumerate(weights):
        results.append({
            "weight_id": weight.identifier,
            "weights": weight.as_dict(),
            "is_fill_only_control": weight == GroupWeights(0.0, 0.0, 1.0),
            "all": _weight_metrics(rows, scores[index]),
            "quality_qualified": _weight_metrics(
                qualified_rows, scores[index, qualified]
            ),
        })
    return results


def _confusion(
    labels: Sequence[str], predictions: Sequence[bool]
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for label, prediction in zip(labels, predictions):
        if label == "pos" and prediction:
            tp += 1
        elif label == "pos":
            fn += 1
        elif prediction:
            fp += 1
        else:
            tn += 1
    positives, negatives = tp + fn, tn + fp
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "recall": None if not positives else float(tp / positives),
        "false_positive_rate": None if not negatives else float(fp / negatives),
    }


def _score_auc_diagnostic(
    labels: Sequence[str], scores: Sequence[float]
) -> dict[str, Any]:
    """Describe ranking for one scorer without implying calibration."""

    normalized = [str(label) for label in labels]
    return {
        "count": len(normalized),
        "label_counts": {
            label: sum(value == label for value in normalized)
            for label in ("pos", "confuser")
        },
        "auc": roc_auc(normalized, [float(score) for score in scores]),
    }


def _leave_one_group_out(
    rows: Sequence[Mapping[str, Any]],
    scores: np.ndarray,
    weights: Sequence[GroupWeights],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    row_groups = [
        canonical_source_group_id(row["source_group"]) for row in rows
    ]
    groups = sorted(set(row_groups))
    predictions: list[dict[str, Any] | None] = [None] * len(rows)
    folds = []
    for heldout in groups:
        train_indices = [
            index for index, row in enumerate(rows)
            if row_groups[index] != heldout and row["quality_qualified"]
        ]
        test_indices = [
            index for index, _row in enumerate(rows)
            if row_groups[index] == heldout
        ]
        train_labels = [str(rows[index]["label"]) for index in train_indices]
        candidates = []
        for weight_index, weight in enumerate(weights):
            train_scores = scores[weight_index, train_indices]
            auc = roc_auc(train_labels, train_scores)
            operating = _operating_point(train_labels, train_scores, 0.05)
            if auc is None or not operating.get("available"):
                continue
            candidates.append((
                float(auc),
                float(operating["recall"]),
                -weight_index,
                weight_index,
                operating,
            ))
        if not candidates:
            raise ValueError(
                f"cannot choose a weight without both classes outside group {heldout!r}"
            )
        _auc, _recall, _tie, selected, operating = max(candidates)
        weight = weights[selected]
        threshold = float(operating["threshold"])
        train_groups = sorted({
            row_groups[index] for index in train_indices
        })
        fold_labels = []
        fold_scores = []
        fold_predictions = []
        fold_qualified_labels = []
        fold_qualified_scores = []
        fold_qualified_predictions = []
        for query_index in test_indices:
            row = rows[query_index]
            score = float(scores[selected, query_index])
            predicted = bool(score >= threshold)
            fold_labels.append(str(row["label"]))
            fold_scores.append(score)
            fold_predictions.append(predicted)
            if row["quality_qualified"]:
                fold_qualified_labels.append(str(row["label"]))
                fold_qualified_scores.append(score)
                fold_qualified_predictions.append(predicted)
            predictions[query_index] = {
                **{key: row.get(key, "") for key in (
                    "sample_id", "mask_path", "mask_sha256", "clip_id",
                    "source_id", "source_group", "label",
                )},
                "quality_qualified": bool(row["quality_qualified"]),
                "selected_weight_id": weight.identifier,
                "distance_weight": weight.distance,
                "orientation_weight": weight.orientation,
                "fill_weight": weight.fill,
                "score": score,
                "train_threshold_at_5pct_fpr": threshold,
                "predicted_positive": predicted,
                "train_qualified_auc": float(_auc),
                "train_qualified_recall_at_5pct_fpr": float(_recall),
                "train_source_groups_json": _stable_json(train_groups),
            }
        folds.append({
            "heldout_source_group": heldout,
            "heldout_count": len(test_indices),
            "train_qualified_count": len(train_indices),
            "train_source_groups": train_groups,
            "selected_weight_id": weight.identifier,
            "selected_weights": weight.as_dict(),
            "train_qualified_auc": float(_auc),
            "train_qualified_operating_point": operating,
            "heldout_metrics_at_train_threshold": _confusion(
                fold_labels, fold_predictions
            ),
            "heldout_quality_qualified_metrics_at_train_threshold": _confusion(
                fold_qualified_labels, fold_qualified_predictions
            ),
            "heldout_selected_scorer_ranking": {
                "all": _score_auc_diagnostic(fold_labels, fold_scores),
                "quality_qualified": _score_auc_diagnostic(
                    fold_qualified_labels, fold_qualified_scores
                ),
                "interpretation": (
                    "Held-out ranking for this fold's single training-selected "
                    "weight. AUC is unavailable when the held-out source group "
                    "contains only one class."
                ),
            },
        })
    completed = [prediction for prediction in predictions if prediction is not None]
    if len(completed) != len(rows):
        raise RuntimeError("internal error: OOF predictions are incomplete")
    qualified = [row for row in completed if row["quality_qualified"]]
    summary = {
        "method": "leave-one-source-group-out-v2",
        "selection_rule": (
            "maximize qualified training AUC, then qualified training recall "
            "at empirical <=5% FPR, then deterministic grid order"
        ),
        "threshold_rule": (
            "selected weight's qualified training threshold at empirical <=5% FPR"
        ),
        "fold_count": len(folds),
        "folds": folds,
        "all": _confusion(
            [str(row["label"]) for row in completed],
            [bool(row["predicted_positive"]) for row in completed],
        ),
        "quality_qualified": _confusion(
            [str(row["label"]) for row in qualified],
            [bool(row["predicted_positive"]) for row in qualified],
        ),
        "pooled_raw_score_auc_diagnostic": {
            "value": roc_auc(
                [str(row["label"]) for row in qualified],
                [float(row["score"]) for row in qualified],
            ),
            "deployable": False,
            "scores_comparable_across_folds": False,
            "reason": (
                "Each held-out source group can select a different descriptor "
                "weight, so raw score magnitudes cannot define one deployable "
                "ranking or threshold. Use the thresholded OOF confusion above "
                "for the selection procedure; use per-fold AUC only where a "
                "fold contains both classes."
            ),
        },
    }
    return summary, completed


def _validate_render_bindings(artifact: DescriptorArtifact) -> list[dict[str, Any]]:
    bindings = artifact.config.get("render_sweep_bindings")
    if not isinstance(bindings, list) or not bindings:
        raise ValueError("descriptor artifact lacks bound render-sweep hashes")
    required = {
        "mesh_id", "mesh_lineage", "asset_id", "manifest_sha256",
        "config_file_sha256", "config_sha256", "model_sha256",
        "pose_convention",
    }
    for index, binding in enumerate(bindings):
        if not isinstance(binding, Mapping) or not required.issubset(binding):
            raise ValueError(f"render binding {index} is incomplete")
        for field in (
            "manifest_sha256", "config_file_sha256", "config_sha256", "model_sha256"
        ):
            value = str(binding[field])
            if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise ValueError(f"render binding {index} has invalid {field}")
    return [dict(binding) for binding in bindings]


def run_weight_sweep(
    artifact_path: os.PathLike[str] | str,
    frozen_corpus: os.PathLike[str] | str,
    *,
    cache_out: os.PathLike[str] | str,
    report_out: os.PathLike[str] | str,
    predictions_out: os.PathLike[str] | str,
    grid_step: float = 0.25,
    batch_size: int = 16,
    quality_config: QualityConfig | None = None,
) -> tuple[Path, Path, Path]:
    """Run a fixed-grid and leakage-safe source-group OOF diagnostic."""

    artifact_input = Path(artifact_path).expanduser().resolve()
    corpus_root = Path(frozen_corpus).expanduser().resolve()
    cache_path = Path(cache_out).expanduser().resolve()
    report_path = Path(report_out).expanduser().resolve()
    predictions_path = Path(predictions_out).expanduser().resolve()
    _new_outputs(
        cache_path, report_path, predictions_path, inputs=(artifact_input,)
    )

    freeze = verify_frozen_corpus(corpus_root)
    artifact = load_descriptor_artifact(artifact_input)
    if artifact.config.get("artifact_type") != ARTIFACT_TYPE:
        raise ValueError("weight sweep requires a boundary descriptor artifact")
    render_bindings = _validate_render_bindings(artifact)
    manifest_path = corpus_root / "manifest.csv"
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        corpus_rows = list(csv.DictReader(handle))

    memory_groups_for_leakage = validated_memory_source_groups(artifact)
    corpus_source_groups = validated_corpus_source_groups(corpus_rows)
    overlap = sorted(memory_groups_for_leakage & corpus_source_groups)
    if overlap:
        raise ValueError(
            "descriptor memory/evaluation source_group overlap: "
            + ", ".join(overlap)
        )

    descriptor_config = DescriptorConfig(**artifact.config["descriptor_config"])
    default_values = descriptor_config.weights
    default_weight = GroupWeights(*default_values)
    weights = deterministic_weight_grid(
        grid_step,
        include=(default_weight, GroupWeights(0.0, 0.0, 1.0)),
    )
    quality_cfg = quality_config or QualityConfig()
    memory_groups = extract_unweighted_groups(
        artifact.descriptors, descriptor_config
    )
    query_groups, rows = _query_groups(
        corpus_root, corpus_rows, descriptor_config, quality_cfg
    )
    similarities = compute_group_similarities(
        memory_groups, query_groups, batch_size=batch_size
    )
    scores, winners = max_scores_for_weights(similarities, weights)
    fixed = _fixed_results(rows, scores, weights)
    for result, weight in zip(fixed, weights):
        result["is_artifact_default"] = weight == default_weight
    oof, predictions = _leave_one_group_out(rows, scores, weights)

    corpus_bindings = {
        filename: sha256_file(corpus_root / filename)
        for filename in (
            "freeze.json", "manifest.csv", "sources.csv", "selection_policy.json"
        )
    }
    cache_config = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": f"{SWEEP_ARTIFACT_TYPE}_group_similarity_cache",
        "descriptor_artifact_sha256": sha256_file(artifact_input),
        "descriptor_matrix_sha256": artifact.config["descriptor_matrix_sha256"],
        "pose_matrix_sha256": artifact.config["pose_matrix_sha256"],
        "metadata_sha256": artifact.config["metadata_sha256"],
        "render_sweep_bindings": render_bindings,
        "corpus_file_sha256": corpus_bindings,
        "corpus_mask_set_sha256": freeze["mask_set_sha256"],
        "descriptor_config": asdict(descriptor_config),
        "group_order": list(GROUP_NAMES),
        "weight_grid": [weight.as_dict() for weight in weights],
        "weight_ids": [weight.identifier for weight in weights],
        "query_count": len(rows),
        "memory_count": len(artifact.descriptors),
    }
    for output in (cache_path, report_path, predictions_path):
        output.parent.mkdir(parents=True, exist_ok=True)
    temporary_cache = _temporary(cache_path)
    temporary_report = _temporary(report_path)
    temporary_predictions = _temporary(predictions_path)
    try:
        with temporary_cache.open("wb") as handle:
            np.savez_compressed(
                handle,
                distance_similarity=similarities["distance"],
                orientation_similarity=similarities["orientation"],
                fill_similarity=similarities["fill"],
                fixed_max_scores=scores,
                fixed_winner_indices=winners,
                weight_id=np.asarray(
                    [weight.identifier for weight in weights], dtype=np.str_
                ),
                sample_id=np.asarray([row["sample_id"] for row in rows], dtype=np.str_),
                memory_id=np.asarray(artifact.metadata["memory_id"], dtype=np.str_),
                config_json=np.asarray(_stable_json(cache_config), dtype=np.str_),
            )
        cache_hash = sha256_file(temporary_cache)
        with temporary_predictions.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=OOF_FIELDS)
            writer.writeheader()
            writer.writerows(predictions)
        predictions_hash = sha256_file(temporary_predictions)

        fill_control = next(
            result for result in fixed if result["is_fill_only_control"]
        )
        default_control = next(
            result for result in fixed if result["is_artifact_default"]
        )
        report = {
            "schema_version": SCHEMA_VERSION,
            "artifact_type": SWEEP_ARTIFACT_TYPE,
            "diagnostic_only": True,
            "promotion": {
                "performed": False,
                "reason": "weight sweep cannot auto-promote a runtime bank",
            },
            "method": {
                "group_similarity": (
                    "exact distance/orientation/fill cosine; computed once in "
                    "deterministic query batches"
                ),
                "max_over_bank": True,
                "grid_step": grid_step,
                "weight_count": len(weights),
                "grid_order": [weight.identifier for weight in weights],
                "fixed_weight_status": "descriptive_same_corpus_only",
                "oof": oof["method"],
            },
            "inputs": {
                "descriptor_artifact": {
                    "path": str(artifact_input),
                    "sha256": sha256_file(artifact_input),
                    "descriptor_matrix_sha256": artifact.config["descriptor_matrix_sha256"],
                    "pose_matrix_sha256": artifact.config["pose_matrix_sha256"],
                    "metadata_sha256": artifact.config["metadata_sha256"],
                    "render_sweep_bindings": render_bindings,
                },
                "frozen_corpus": {
                    "path": str(corpus_root),
                    "verification": freeze,
                    "file_sha256": corpus_bindings,
                },
            },
            "leakage_check": {
                "status": "passed",
                "bank_corpus_source_group_overlap": [],
                "weight_selection": "leave-one-source-group-out",
            },
            "quality_config": asdict(quality_cfg),
            "fixed_weight_results": fixed,
            "controls": {
                "fill_only": fill_control,
                "artifact_default": default_control,
            },
            "leave_one_source_group_out": oof,
            "outputs": {
                "group_similarity_cache": {
                    "path": str(cache_path), "sha256": cache_hash,
                },
                "oof_predictions": {
                    "path": str(predictions_path), "sha256": predictions_hash,
                },
                "report": {"path": str(report_path)},
            },
        }
        temporary_report.write_text(
            _stable_json(report, indent=2) + "\n", encoding="utf-8"
        )
        _new_outputs(
            cache_path, report_path, predictions_path, inputs=(artifact_input,)
        )
        os.replace(temporary_cache, cache_path)
        os.replace(temporary_predictions, predictions_path)
        os.replace(temporary_report, report_path)
    finally:
        temporary_cache.unlink(missing_ok=True)
        temporary_report.unlink(missing_ok=True)
        temporary_predictions.unlink(missing_ok=True)
    return cache_path, report_path, predictions_path


__all__ = [
    "GROUP_NAMES",
    "GROUP_SLICES",
    "GroupWeights",
    "OOF_FIELDS",
    "SCHEMA_VERSION",
    "SWEEP_ARTIFACT_TYPE",
    "compute_group_similarities",
    "deterministic_weight_grid",
    "extract_unweighted_groups",
    "max_scores_for_weights",
    "run_weight_sweep",
]
