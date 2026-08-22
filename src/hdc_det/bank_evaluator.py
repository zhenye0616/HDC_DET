"""Reusable leakage-safe evaluation for silhouette memory banks.

The evaluator consumes the frozen raw-mask corpus produced by
``tools/build_eval_corpus.py``.  It never mutates or canonicalizes corpus
artifacts itself; canonicalization remains the bank's responsibility.

Example::

    uv run python tools/eval_bank.py \
        --bank data/bank_clean.npz \
        --corpus footage/eval_corpus \
        --bank-manifest data/bank_clean.manifest.csv \
        --label-overrides footage/eval_corpus/label_overrides.csv \
        --output data/evaluation/eval_clean.json \
        --queries-output data/evaluation/eval_clean.queries.csv

By default, a shared ``source_group`` between an active bank memory and a
primary evaluation query is a hard error.  ``--exclude-overlap`` changes that
policy to leave-one-source-group-out scoring: same-group memories are removed
separately for each query before selecting its winner.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image

from hdc_det.hdc import LOOSE_THRESHOLD, STRICT_THRESHOLD
from hdc_det.mask_quality import QualityConfig, analyze_mask
from hdc_det.output_safety import assert_safe_output_path


SCHEMA_VERSION = 1
VALID_LABELS = {"pos", "confuser"}
OVERRIDE_LABELS = VALID_LABELS | {"exclude"}

# Optional frozen-corpus provenance/classification carried through to every
# per-query output.  These are deliberately not required for legacy manifests.
QUERY_METADATA_FIELDS = (
    "source_id",
    "collection_group",
    "split",
    "negative_kind",
    "object_class",
    "junk_type",
    "review_status",
)

# Negative taxonomy fields get threshold-aware report slices.  Source-group
# metrics already have their own top-level report, while review/split fields
# are provenance and benchmark controls rather than confuser classes.
NEGATIVE_SLICE_FIELDS = ("negative_kind", "object_class", "junk_type")


class EvaluationError(ValueError):
    """Raised when an evaluation would be invalid or leakage-prone."""


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    value = str(value).strip()
    if not value or value.lower() in {"none", "null", "nan"}:
        return None
    return value


def _source_group_id(value: Any) -> str | None:
    """Canonical comparison key while retaining original labels for display."""

    text = _text(value)
    return None if text is None else text.casefold()


def _truthy(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _jsonable(value: Any) -> Any:
    """Convert numpy/path values to strict JSON-safe Python values."""

    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact(path: str | os.PathLike[str] | None) -> dict[str, Any] | None:
    if path is None:
        return None
    resolved = Path(path).resolve()
    return {"path": str(resolved), "sha256": sha256_file(resolved)}


def load_label_overrides(
    path: str | os.PathLike[str] | None,
) -> dict[str, dict[str, str | None]]:
    """Read ``clip_id,label[,reason]`` overrides.

    Labels are ``pos``, ``confuser``, or ``exclude``.  Repeating the same
    assignment is accepted; conflicting duplicate assignments are rejected.
    """

    if path is None:
        return {}
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = {"clip_id", "label"} - fields
        if missing:
            raise EvaluationError(
                f"label overrides missing columns: {', '.join(sorted(missing))}"
            )
        overrides: dict[str, dict[str, str | None]] = {}
        for line_no, row in enumerate(reader, start=2):
            clip_id = _text(row.get("clip_id"))
            if clip_id is None or clip_id.startswith("#"):
                continue
            label = (_text(row.get("label")) or "").lower()
            if label not in OVERRIDE_LABELS:
                raise EvaluationError(
                    f"invalid override label {label!r} on line {line_no}; "
                    f"expected one of {sorted(OVERRIDE_LABELS)}"
                )
            prior = overrides.get(clip_id)
            if prior is not None and prior["label"] != label:
                raise EvaluationError(
                    f"conflicting label overrides for clip {clip_id!r}"
                )
            overrides[clip_id] = {
                "label": label,
                "reason": _text(row.get("reason")),
            }
    return overrides


def _load_manifest(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        required = {"mask_path", "clip_id", "label"}
        missing = required - fields
        if missing:
            raise EvaluationError(
                f"corpus manifest missing columns: {', '.join(sorted(missing))}"
            )
        rows = [dict(row) for row in reader]
    if not rows:
        raise EvaluationError(f"corpus manifest is empty: {path}")
    return rows


def _load_json_or_jsonl(path: Path) -> Any:
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        rows = []
        with open(path, encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise EvaluationError(
                        f"invalid JSONL in {path} line {line_no}: {exc}"
                    ) from exc
        return rows
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_bank_manifest(
    path: str | os.PathLike[str], expected_count: int | None = None
) -> list[dict[str, Any]]:
    """Load a per-memory CSV, JSON, or JSONL provenance sidecar.

    When ``expected_count`` is supplied, the sidecar must describe every bank
    index exactly once.  This fail-closed check prevents a partially written
    provenance file from silently weakening leakage protection.
    """

    manifest_path = Path(path)
    if manifest_path.suffix.lower() == ".csv":
        with open(manifest_path, newline="", encoding="utf-8-sig") as handle:
            payload: Any = [dict(row) for row in csv.DictReader(handle)]
    else:
        payload = _load_json_or_jsonl(manifest_path)

    if isinstance(payload, Mapping):
        if isinstance(payload.get("memories"), list):
            payload = payload["memories"]
        elif all(isinstance(v, Mapping) for v in payload.values()):
            payload = [dict(v, index=k) for k, v in payload.items()]
        else:
            raise EvaluationError(
                f"bank manifest {manifest_path} must contain a memory list"
            )
    if not isinstance(payload, list) or not all(
        isinstance(row, Mapping) for row in payload
    ):
        raise EvaluationError(
            f"bank manifest {manifest_path} must be a list of objects"
        )

    indexed: dict[int, dict[str, Any]] = {}
    for ordinal, original in enumerate(payload):
        row = dict(original)
        raw_index = row.get("index", row.get("memory_index", ordinal))
        try:
            index = int(raw_index)
        except (TypeError, ValueError) as exc:
            raise EvaluationError(
                f"invalid memory index {raw_index!r} in {manifest_path}"
            ) from exc
        if index in indexed:
            raise EvaluationError(
                f"duplicate memory index {index} in {manifest_path}"
            )
        indexed[index] = row

    if expected_count is not None:
        expected = set(range(expected_count))
        actual = set(indexed)
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise EvaluationError(
                "bank manifest index coverage mismatch: "
                f"missing={missing[:10]}, extra={extra[:10]}"
            )
        return [indexed[i] for i in range(expected_count)]
    return [indexed[i] for i in sorted(indexed)]


def _bank_count(bank: Any) -> int:
    for attr in ("M", "F", "sources", "poses"):
        value = getattr(bank, attr, None)
        if value is not None:
            return int(len(value))
    raise EvaluationError("cannot determine bank memory count")


def _metadata_rows(bank: Any, count: int) -> list[dict[str, Any]]:
    """Project Bank.metadata's supported shapes into one dict per memory."""

    rows: list[dict[str, Any]] = [{} for _ in range(count)]
    metadata = getattr(bank, "metadata", None)
    if metadata is None:
        return rows
    if isinstance(metadata, (list, tuple)):
        if len(metadata) != count or not all(
            isinstance(row, Mapping) for row in metadata
        ):
            raise EvaluationError("bank metadata list must have one dict per memory")
        return [dict(row) for row in metadata]
    if not isinstance(metadata, Mapping):
        raise EvaluationError("bank metadata must be a dict or per-memory list")
    if isinstance(metadata.get("memories"), list):
        memories = metadata["memories"]
        if len(memories) != count or not all(
            isinstance(row, Mapping) for row in memories
        ):
            raise EvaluationError(
                "bank metadata['memories'] must have one dict per memory"
            )
        return [dict(row) for row in memories]

    # Current Bank stores a dictionary of per-row arrays.  Scalar aggregate
    # metadata is intentionally not copied onto every winner.
    for key, values in metadata.items():
        if isinstance(values, np.ndarray) and values.ndim >= 1:
            sequence: Any = values
        elif isinstance(values, (list, tuple)):
            sequence = values
        else:
            continue
        if len(sequence) != count:
            continue
        for index in range(count):
            rows[index][str(key)] = _jsonable(sequence[index])
    return rows


def validate_bank_manifest_binding(
    bank: Any,
    sidecar_rows: Sequence[Mapping[str, Any]],
    bank_path: str | os.PathLike[str] | None,
    *,
    allow_unbound_legacy: bool = False,
) -> list[str]:
    """Prove that a per-memory sidecar belongs to ``bank_path`` and ``bank``.

    Current sidecars repeat the bank artifact's SHA-256 on every row.  All
    rows must contain the same non-empty digest, and that digest must match
    the artifact bytes.  When the bank embeds ``memory_id`` metadata, those
    IDs must also match the sidecar at every index; this detects same-length
    row reordering even if a sidecar hash was copied incorrectly.

    ``allow_unbound_legacy`` is an explicit compatibility escape hatch only
    for old sidecars where *every* ``bank_sha256`` is absent.  It never
    permits a partial, inconsistent, malformed, or incorrect digest, and it
    never disables memory-ID validation.
    """

    count = _bank_count(bank)
    if len(sidecar_rows) != count:
        raise EvaluationError(
            f"bank manifest has {len(sidecar_rows)} rows; bank has {count}"
        )

    raw_hashes = [_text(row.get("bank_sha256")) for row in sidecar_rows]
    present_hashes = [value for value in raw_hashes if value is not None]
    warnings: list[str] = []
    if not present_hashes:
        if allow_unbound_legacy:
            warnings.append(
                "accepted legacy bank manifest without bank_sha256 binding; "
                "artifact identity could not be verified"
            )
        else:
            raise EvaluationError(
                "bank manifest is unbound: bank_sha256 is missing from every "
                "row; rebuild it or explicitly pass "
                "--allow-unbound-bank-manifest for a trusted legacy sidecar"
            )
    else:
        missing_indices = [
            index for index, value in enumerate(raw_hashes) if value is None
        ]
        if missing_indices:
            raise EvaluationError(
                "bank manifest has missing bank_sha256 values at indices "
                f"{missing_indices[:10]}"
            )
        normalized = {value.lower() for value in present_hashes}
        if len(normalized) != 1:
            raise EvaluationError(
                "bank manifest contains inconsistent bank_sha256 values"
            )
        expected_hash = next(iter(normalized))
        try:
            valid_hex = len(expected_hash) == 64 and int(expected_hash, 16) >= 0
        except ValueError:
            valid_hex = False
        if not valid_hex:
            raise EvaluationError(
                f"bank manifest has malformed bank_sha256 {expected_hash!r}"
            )
        if bank_path is None:
            raise EvaluationError(
                "bank_path is required to verify a supplied bank manifest"
            )
        actual_hash = sha256_file(bank_path)
        if expected_hash != actual_hash.lower():
            raise EvaluationError(
                "bank manifest bank_sha256 does not match the bank artifact: "
                f"manifest={expected_hash}, artifact={actual_hash}"
            )

    embedded_rows = _metadata_rows(bank, count)
    embedded_ids = [_text(row.get("memory_id")) for row in embedded_rows]
    if any(memory_id is not None for memory_id in embedded_ids):
        for index, embedded_id in enumerate(embedded_ids):
            if embedded_id is None:
                continue
            sidecar_id = _text(sidecar_rows[index].get("memory_id"))
            if sidecar_id is None:
                raise EvaluationError(
                    "bank manifest is missing memory_id at index "
                    f"{index}; bank embeds {embedded_id!r}"
                )
            if sidecar_id != embedded_id:
                raise EvaluationError(
                    "bank manifest memory_id mismatch at index "
                    f"{index}: sidecar={sidecar_id!r}, bank={embedded_id!r}"
                )
    return warnings


def _fallback_family(source: str | None) -> str:
    if not source:
        return "unknown"
    return source.split(":", 1)[0]


def _alias_source_groups(metadata: Mapping[str, Any]) -> set[str]:
    groups: set[str] = set()
    raw = metadata.get("aliases_json")
    if raw is not None and raw != "":
        try:
            aliases = json.loads(raw) if isinstance(raw, str) else raw
        except (json.JSONDecodeError, TypeError) as exc:
            raise EvaluationError("invalid aliases_json in bank provenance") from exc
        if not isinstance(aliases, list):
            raise EvaluationError("aliases_json must be a JSON list")
        for ordinal, alias in enumerate(aliases):
            if not isinstance(alias, Mapping):
                raise EvaluationError(
                    f"aliases_json entry {ordinal} must be an object"
                )
            group = _text(alias.get("source_group", alias.get("group")))
            if group:
                groups.add(group)

    # Clean-bank artifacts also embed this compact denormalization so leakage
    # remains detectable without hydrating full alias records.
    raw_groups = metadata.get("alias_source_groups")
    if raw_groups is not None and raw_groups != "":
        try:
            values = (
                json.loads(raw_groups)
                if isinstance(raw_groups, str)
                else raw_groups
            )
        except (json.JSONDecodeError, TypeError) as exc:
            raise EvaluationError(
                "invalid alias_source_groups in bank provenance"
            ) from exc
        if not isinstance(values, (list, tuple, np.ndarray)):
            raise EvaluationError("alias_source_groups must be a JSON list")
        for value in values:
            group = _text(value)
            if group:
                groups.add(group)
    return groups


def _memory_records(
    bank: Any, sidecar_rows: Sequence[Mapping[str, Any]] | None
) -> tuple[list[dict[str, Any]], list[str]]:
    count = _bank_count(bank)
    rows = _metadata_rows(bank, count)
    warnings: list[str] = []
    if sidecar_rows is not None:
        if len(sidecar_rows) != count:
            raise EvaluationError(
                f"bank manifest has {len(sidecar_rows)} rows; bank has {count}"
            )
        for index, sidecar in enumerate(sidecar_rows):
            # Explicit sidecar provenance wins over embedded metadata.  Empty
            # strings are retained only where meaningful; otherwise embedded
            # data remains available.
            for key, value in sidecar.items():
                if _text(value) is not None or value not in (None, ""):
                    rows[index][str(key)] = _jsonable(value)

    sources = getattr(bank, "sources", [None] * count)
    poses = getattr(bank, "poses", [None] * count)
    records = []
    derived_legacy_groups = 0
    for index in range(count):
        metadata = dict(rows[index])
        source = _text(metadata.get("source")) or _text(sources[index])
        family = (
            _text(metadata.get("family"))
            or _text(metadata.get("source_family"))
            or _fallback_family(source)
        )
        source_group = _text(
            metadata.get("source_group", metadata.get("group"))
        )
        groups = {source_group} if source_group else set()
        groups.update(_alias_source_groups(metadata))
        if not groups and source and source.startswith("real:"):
            legacy_group = _text(source.split(":", 1)[1])
            if legacy_group:
                groups.add(legacy_group)
                source_group = legacy_group
                derived_legacy_groups += 1

        pose_value: Any = poses[index]
        pose = _jsonable(pose_value)
        if not isinstance(pose, list):
            pose = None
        record = {
            "index": index,
            "memory_id": _text(metadata.get("memory_id")) or f"memory:{index}",
            "family": family,
            "source": source,
            "source_group": source_group,
            "source_groups": sorted(groups),
            "source_group_ids": sorted({
                identifier
                for group in groups
                if (identifier := _source_group_id(group)) is not None
            }),
            "pose": pose,
            "metadata": _jsonable(metadata),
        }
        records.append(record)
    if derived_legacy_groups:
        warnings.append(
            f"derived source_group from legacy real:<origin> source for "
            f"{derived_legacy_groups} memories"
        )
    return records, warnings


def _family_set(values: Iterable[str] | None) -> set[str]:
    out: set[str] = set()
    for value in values or []:
        out.update(part.strip() for part in str(value).split(",") if part.strip())
    return out


def _score_vector(bank: Any, mask: np.ndarray) -> np.ndarray | None:
    method = getattr(bank, "score_vector", None)
    if callable(method):
        scores = method(mask)
    else:  # Compatibility with the legacy RFF Bank while migrating artifacts.
        from hdc_det.hdc import normalize_mask

        vector = normalize_mask(mask)
        if vector is None:
            return None
        representation = getattr(bank, "representation", "rff")
        if representation == "exact_cosine":
            raw = np.asarray(bank.M) @ vector
            gamma = float(getattr(bank, "gamma", 2.0))
            scores = np.exp(-2.0 * gamma * (1.0 - raw))
        else:
            scores = np.asarray(bank.M) @ bank.encoder.encode(vector)[0]
    if scores is None:
        return None
    return np.asarray(scores, dtype=np.float64).reshape(-1)


def _raw_cosine_vector(bank: Any, mask: np.ndarray) -> np.ndarray | None:
    method = getattr(bank, "raw_cosine_vector", None)
    if callable(method):
        raw = method(mask)
        if raw is not None:
            return np.asarray(raw, dtype=np.float64).reshape(-1)
    if getattr(bank, "representation", None) == "exact_cosine":
        from hdc_det.hdc import normalize_mask

        vector = normalize_mask(mask)
        if vector is not None:
            return np.asarray(bank.M, dtype=np.float64) @ vector
    return None


def _score_stats(values: Iterable[float]) -> dict[str, float | int | None]:
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "count": 0,
            "min": None,
            "p10": None,
            "median": None,
            "mean": None,
            "p90": None,
            "max": None,
        }
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "p10": float(np.quantile(arr, 0.10)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p90": float(np.quantile(arr, 0.90)),
        "max": float(np.max(arr)),
    }


def roc_auc(labels: Sequence[str], scores: Sequence[float]) -> float | None:
    """Tie-aware ROC AUC without a scikit-learn dependency."""

    pos = np.asarray([s for y, s in zip(labels, scores) if y == "pos"])
    neg = np.asarray([s for y, s in zip(labels, scores) if y == "confuser"])
    if pos.size == 0 or neg.size == 0:
        return None
    # Probability that a random positive outranks a random negative, counting
    # ties as half.  Chunking bounds peak memory for larger future corpora.
    wins = 0.0
    chunk = 4096
    for start in range(0, pos.size, chunk):
        comparison = pos[start : start + chunk, None] - neg[None, :]
        wins += float(np.count_nonzero(comparison > 0))
        wins += 0.5 * float(np.count_nonzero(comparison == 0))
    return wins / float(pos.size * neg.size)


def _binary_metrics(
    queries: Sequence[Mapping[str, Any]], threshold: float
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for query in queries:
        score = query.get("score")
        label = query.get("label")
        if label not in VALID_LABELS:
            continue
        # UNSCORED is an abstention/rejection, not a row that may disappear
        # from the denominator.  This keeps empty or otherwise unscoreable
        # positives as false negatives and unscoreable confusers as true
        # negatives at every operating threshold.
        predicted_positive = score is not None and float(score) >= threshold
        if label == "pos" and predicted_positive:
            tp += 1
        elif label == "pos":
            fn += 1
        elif predicted_positive:
            fp += 1
        else:
            tn += 1
    positives, negatives = tp + fn, tn + fp
    predicted = tp + fp
    total = positives + negatives
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "predicted_positive": predicted,
        "recall": float(tp / positives) if positives else None,
        "false_positive_rate": float(fp / negatives) if negatives else None,
        "precision": float(tp / predicted) if predicted else None,
        "specificity": float(tn / negatives) if negatives else None,
        "accuracy": float((tp + tn) / total) if total else None,
    }


def _slice_summary(
    queries: Sequence[Mapping[str, Any]], thresholds: Mapping[str, float]
) -> dict[str, Any]:
    scored = [q for q in queries if q.get("score") is not None]
    labeled = [q for q in queries if q.get("label") in VALID_LABELS]
    labels_all = [q.get("label") for q in labeled]
    labels = [q.get("label") for q in scored]
    scores = [float(q["score"]) for q in scored]
    auc_unscored_count = sum(q.get("score") is None for q in labeled)
    return {
        "count": len(queries),
        "scored_count": len(scored),
        "unscored_count": len(queries) - len(scored),
        "label_counts": {
            "pos": sum(label == "pos" for label in labels_all),
            "confuser": sum(label == "confuser" for label in labels_all),
        },
        "scores": _score_stats(scores),
        "scores_by_label": {
            label: _score_stats(
                float(q["score"])
                for q in scored
                if q.get("label") == label
            )
            for label in ("pos", "confuser")
        },
        "auc": (
            None if auc_unscored_count else roc_auc(labels, scores)
        ),
        "auc_unscored_count": auc_unscored_count,
        "auc_status": (
            "unavailable_unscored_queries"
            if auc_unscored_count
            else "available_or_single_class"
        ),
        "threshold_metrics": {
            name: _binary_metrics(queries, threshold)
            for name, threshold in thresholds.items()
        },
    }


def _group_summaries(
    queries: Sequence[Mapping[str, Any]],
    key: str,
    thresholds: Mapping[str, float],
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for query in queries:
        value = _text(query.get(key)) or "unknown"
        grouped[value].append(query)
    return {
        value: _slice_summary(grouped[value], thresholds)
        for value in sorted(grouped)
    }


def _macro_summary(
    unit_summaries: Mapping[str, Mapping[str, Any]],
    thresholds: Mapping[str, float],
) -> dict[str, Any]:
    out: dict[str, Any] = {"unit_count": len(unit_summaries)}
    auc_values = [
        float(summary["auc"])
        for summary in unit_summaries.values()
        if summary.get("auc") is not None
    ]
    out["auc"] = float(np.mean(auc_values)) if auc_values else None
    out["auc_unit_count"] = len(auc_values)
    out["threshold_metrics"] = {}
    for name in thresholds:
        recalls, fprs, precisions = [], [], []
        for summary in unit_summaries.values():
            metrics = summary["threshold_metrics"][name]
            if metrics["recall"] is not None:
                recalls.append(float(metrics["recall"]))
            if metrics["false_positive_rate"] is not None:
                fprs.append(float(metrics["false_positive_rate"]))
            if metrics["precision"] is not None:
                precisions.append(float(metrics["precision"]))
        out["threshold_metrics"][name] = {
            "macro_recall": float(np.mean(recalls)) if recalls else None,
            "worst_unit_recall": float(np.min(recalls)) if recalls else None,
            "recall_unit_count": len(recalls),
            "macro_false_positive_rate": (
                float(np.mean(fprs)) if fprs else None
            ),
            "worst_unit_false_positive_rate": (
                float(np.max(fprs)) if fprs else None
            ),
            "false_positive_rate_unit_count": len(fprs),
            "macro_precision": (
                float(np.mean(precisions)) if precisions else None
            ),
            "precision_unit_count": len(precisions),
        }
    return out


def _winner_verdict(score: float, strict: float, loose: float) -> str:
    if score >= strict:
        return "MATCH_STRICT"
    if score >= loose:
        return "MATCH_LOOSE"
    return "REJECT"


def _mask_path(corpus_root: Path, relative_or_absolute: str) -> Path:
    path = Path(relative_or_absolute)
    return path if path.is_absolute() else corpus_root / path


def evaluate_bank(
    bank: Any,
    manifest_path: str | os.PathLike[str],
    *,
    corpus_root: str | os.PathLike[str] | None = None,
    bank_path: str | os.PathLike[str] | None = None,
    bank_manifest_path: str | os.PathLike[str] | None = None,
    allow_unbound_bank_manifest: bool = False,
    label_overrides_path: str | os.PathLike[str] | None = None,
    label_overrides: Mapping[str, Any] | None = None,
    include_families: Iterable[str] | None = None,
    exclude_families: Iterable[str] | None = None,
    exclude_overlap: bool = False,
    positive_only: bool = False,
    include_suspect: bool = False,
    qualified_only: bool = False,
    quality_config: QualityConfig | None = None,
    strict_threshold: float = STRICT_THRESHOLD,
    loose_threshold: float = LOOSE_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate a loaded bank and return a self-contained report dictionary."""

    manifest = Path(manifest_path).resolve()
    root = Path(corpus_root).resolve() if corpus_root else manifest.parent
    if strict_threshold < loose_threshold:
        raise EvaluationError("strict threshold must be >= loose threshold")
    quality_cfg = quality_config or QualityConfig()
    thresholds = {
        "loose": float(loose_threshold),
        "strict": float(strict_threshold),
    }
    warnings: list[str] = []

    rows = _load_manifest(manifest)
    overrides = load_label_overrides(label_overrides_path)
    if label_overrides:
        for clip_id, value in label_overrides.items():
            if isinstance(value, Mapping):
                label = str(value.get("label", "")).lower()
                reason = _text(value.get("reason"))
            else:
                label = str(value).lower()
                reason = None
            if label not in OVERRIDE_LABELS:
                raise EvaluationError(
                    f"invalid in-memory override for {clip_id!r}: {label!r}"
                )
            prior = overrides.get(str(clip_id))
            if prior and prior["label"] != label:
                raise EvaluationError(
                    f"conflicting overrides for clip {clip_id!r}"
                )
            overrides[str(clip_id)] = {"label": label, "reason": reason}

    count = _bank_count(bank)
    sidecar = (
        load_bank_manifest(bank_manifest_path, expected_count=count)
        if bank_manifest_path
        else None
    )
    if sidecar is not None:
        warnings.extend(
            validate_bank_manifest_binding(
                bank,
                sidecar,
                bank_path,
                allow_unbound_legacy=allow_unbound_bank_manifest,
            )
        )
    memories, memory_warnings = _memory_records(bank, sidecar)
    warnings.extend(memory_warnings)

    included_families = _family_set(include_families)
    excluded_families = _family_set(exclude_families)
    active = np.asarray(
        [
            (not included_families or memory["family"] in included_families)
            and memory["family"] not in excluded_families
            for memory in memories
        ],
        dtype=bool,
    )
    if not np.any(active):
        raise EvaluationError("family filters exclude every bank memory")

    prepared: list[dict[str, Any]] = []
    override_excluded = 0
    clips_seen = set()
    for ordinal, row in enumerate(rows):
        clip_id = _text(row.get("clip_id"))
        if clip_id is None:
            raise EvaluationError(f"manifest row {ordinal + 2} has no clip_id")
        clips_seen.add(clip_id)
        original_label = (_text(row.get("label")) or "").lower()
        override = overrides.get(clip_id)
        label = str(override["label"]) if override else original_label
        if label == "exclude":
            override_excluded += 1
            continue
        if label not in VALID_LABELS:
            raise EvaluationError(
                f"invalid label {label!r} for clip {clip_id!r}; "
                "use pos or confuser"
            )
        suspect = _truthy(row.get("suspect"))
        source_group = _text(row.get("source_group", row.get("group")))
        primary_reasons: list[str] = []
        if suspect and not include_suspect:
            primary_reasons.append("suspect")
        prepared.append(
            {
                "manifest_ordinal": ordinal,
                "row": row,
                "clip_id": clip_id,
                "original_label": original_label,
                "label": label,
                "label_override_reason": override.get("reason") if override else None,
                "suspect": suspect,
                "source_group": source_group,
                "source_group_id": _source_group_id(source_group),
                "primary_exclusion_reasons": primary_reasons,
            }
        )

    unmatched_overrides = sorted(set(overrides) - clips_seen)
    if unmatched_overrides:
        warnings.append(
            "label overrides matched no corpus clip: "
            + ", ".join(unmatched_overrides)
        )
    if override_excluded:
        warnings.append(
            f"label overrides excluded {override_excluded} corpus queries"
        )

    primary_pre_quality = [
        item for item in prepared if not item["primary_exclusion_reasons"]
    ]
    missing_primary_groups = sorted(
        {
            item["clip_id"]
            for item in primary_pre_quality
            if not item["source_group"]
        }
    )
    if missing_primary_groups:
        raise EvaluationError(
            "primary evaluation queries are missing source_group provenance "
            "for clips: "
            + ", ".join(missing_primary_groups)
        )
    primary_group_labels = {
        item["source_group"]
        for item in primary_pre_quality
        if item["source_group"]
    }
    primary_groups = {
        item["source_group_id"]
        for item in primary_pre_quality
        if item["source_group_id"]
    }
    active_bank_group_labels: set[str] = set()
    active_bank_groups: set[str] = set()
    for index, memory in enumerate(memories):
        if active[index]:
            active_bank_group_labels.update(memory["source_groups"])
            active_bank_groups.update(memory["source_group_ids"])
    missing_derived_group_indices = [
        index
        for index, memory in enumerate(memories)
        if active[index]
        and memory["family"]
        in {"real", "camera", "real_silhouette", "drawing"}
        and not memory["source_groups"]
    ]
    if missing_derived_group_indices:
        raise EvaluationError(
            "active real/drawing bank memories are missing source_group "
            f"provenance at indices {missing_derived_group_indices[:10]}"
        )
    overlapping_groups = sorted(primary_groups & active_bank_groups)
    if overlapping_groups and not exclude_overlap:
        raise EvaluationError(
            "bank/evaluation source_group overlap: "
            + ", ".join(overlapping_groups)
            + "; remove leaking memories or pass --exclude-overlap for "
            "per-query leave-one-group-out scoring"
        )
    if not active_bank_groups:
        warnings.append(
            "active bank memories have no source_group provenance; leakage "
            "could not be fully verified"
        )

    # Class validity is checked on the declared primary population before
    # scoring so an invalid benchmark fails without doing expensive matmuls.
    class_counts = {
        label: sum(item["label"] == label for item in primary_pre_quality)
        for label in ("pos", "confuser")
    }
    if class_counts["pos"] == 0:
        raise EvaluationError("primary evaluation population has no positives")
    if class_counts["confuser"] == 0:
        if not positive_only:
            raise EvaluationError(
                "primary evaluation population has no confusers; pass "
                "--positive-only to run diagnostics without AUC/FPR claims"
            )
        warnings.append(
            "positive-only evaluation: AUC, FPR, specificity, and calibrated "
            "threshold claims are unavailable"
        )

    query_results: list[dict[str, Any]] = []
    mask_digest = hashlib.sha256()
    for item in prepared:
        row = item["row"]
        mask_name = _text(row.get("mask_path"))
        if mask_name is None:
            raise EvaluationError(
                f"manifest row for {item['clip_id']!r} has no mask_path"
            )
        path = _mask_path(root, mask_name).resolve()
        if not path.is_file():
            raise EvaluationError(f"missing corpus mask: {path}")
        mask_hash = sha256_file(path)
        mask_digest.update(mask_name.encode("utf-8"))
        mask_digest.update(b"\0")
        mask_digest.update(bytes.fromhex(mask_hash))
        with Image.open(path) as image:
            mask = np.asarray(image) != 0
        quality = analyze_mask(mask, quality_cfg)

        primary_reasons = list(item["primary_exclusion_reasons"])
        if qualified_only and not quality["qualified"]:
            primary_reasons.append("quality_unqualified")
        primary = not primary_reasons

        eligible = active.copy()
        query_group = item["source_group"]
        query_group_id = item["source_group_id"]
        overlap_indices: list[int] = []
        if query_group_id:
            overlap_indices = [
                index
                for index, memory in enumerate(memories)
                if (
                    active[index]
                    and query_group_id in memory["source_group_ids"]
                )
            ]
            if exclude_overlap and overlap_indices:
                eligible[overlap_indices] = False

        scores = _score_vector(bank, mask)
        raw_cosines = _raw_cosine_vector(bank, mask)
        score: float | None = None
        raw_cosine: float | None = None
        winner: dict[str, Any] | None = None
        unscored_reason: str | None = None
        if scores is None:
            unscored_reason = "empty_mask"
        elif scores.size != count:
            raise EvaluationError(
                f"bank score_vector returned {scores.size} scores for {count} memories"
            )
        else:
            finite_eligible = eligible & np.isfinite(scores)
            if not np.any(finite_eligible):
                unscored_reason = "no_eligible_memories"
            else:
                masked_scores = np.where(finite_eligible, scores, -np.inf)
                winner_index = int(np.argmax(masked_scores))
                score = float(scores[winner_index])
                if raw_cosines is not None:
                    if raw_cosines.size != count:
                        raise EvaluationError(
                            "bank raw_cosine_vector length does not match memories"
                        )
                    if np.isfinite(raw_cosines[winner_index]):
                        raw_cosine = float(raw_cosines[winner_index])
                winner = dict(memories[winner_index])

        verdict = (
            _winner_verdict(score, strict_threshold, loose_threshold)
            if score is not None
            else "UNSCORED"
        )
        result: dict[str, Any] = {
            "mask_path": mask_name,
            "mask_sha256": mask_hash,
            "clip_id": item["clip_id"],
            "label": item["label"],
            "original_label": item["original_label"],
            "label_override_reason": item["label_override_reason"],
            "domain": _text(row.get("domain")),
            "source_group": query_group,
            **{
                field: _text(row.get(field))
                for field in QUERY_METADATA_FIELDS
            },
            "suspect": item["suspect"],
            "primary": primary,
            "primary_exclusion_reasons": primary_reasons,
            "row": _text(row.get("row")),
            "frame": _text(row.get("frame")),
            "score": score,
            "raw_cosine": raw_cosine,
            "verdict": verdict,
            "unscored_reason": unscored_reason,
            "overlap_memory_count": len(overlap_indices),
            "overlap_excluded": bool(exclude_overlap and overlap_indices),
            "winner_index": winner["index"] if winner else None,
            "winner_memory_id": winner["memory_id"] if winner else None,
            "winner_family": winner["family"] if winner else None,
            "winner_source": winner["source"] if winner else None,
            "winner_source_group": winner["source_group"] if winner else None,
            "winner_source_groups": winner["source_groups"] if winner else [],
            "winner_pose": winner["pose"] if winner else None,
            "winner_metadata": winner["metadata"] if winner else None,
            "quality": quality,
        }
        query_results.append(_jsonable(result))

    suspect_excluded_count = sum(
        "suspect" in q["primary_exclusion_reasons"] for q in query_results
    )
    if suspect_excluded_count:
        warnings.append(
            f"excluded {suspect_excluded_count} suspect queries from primary metrics"
        )
    quality_excluded_count = sum(
        "quality_unqualified" in q["primary_exclusion_reasons"]
        for q in query_results
    )
    if quality_excluded_count:
        warnings.append(
            f"excluded {quality_excluded_count} quality-unqualified queries "
            "from primary metrics"
        )
    unscored_count = sum(q["score"] is None for q in query_results)
    if unscored_count:
        warnings.append(f"{unscored_count} queries could not be scored")

    primary_queries = [q for q in query_results if q["primary"]]
    primary_unscored_count = sum(q["score"] is None for q in primary_queries)
    if primary_unscored_count:
        warnings.append(
            f"AUC unavailable because {primary_unscored_count} primary queries "
            "were unscored; threshold metrics count them as rejections"
        )
    primary_label_counts = {
        label: sum(q["label"] == label for q in primary_queries)
        for label in ("pos", "confuser")
    }
    if primary_label_counts["pos"] == 0:
        raise EvaluationError(
            "quality/suspect filters leave no positives in primary metrics"
        )
    if primary_label_counts["confuser"] == 0 and not positive_only:
        raise EvaluationError(
            "quality/suspect filters leave no confusers in primary metrics; "
            "pass --positive-only only for positive diagnostics"
        )

    per_clip = _group_summaries(primary_queries, "clip_id", thresholds)
    per_source_group = _group_summaries(
        primary_queries, "source_group", thresholds
    )
    primary_confusers = [
        query for query in primary_queries if query["label"] == "confuser"
    ]
    negative_slice_metrics = {}
    for field in NEGATIVE_SLICE_FIELDS:
        classified = [
            query for query in primary_confusers if _text(query.get(field))
        ]
        if classified:
            # Blank classifications are intentionally absent instead of being
            # reported as an actionable "unknown" confuser class.
            negative_slice_metrics[field] = _group_summaries(
                classified, field, thresholds
            )

    # Quality and resolution diagnostics use the non-suspect population even
    # when --qualified-only changes the primary metric population.
    diagnostic_queries = [
        q
        for q in query_results
        if include_suspect or "suspect" not in q["primary_exclusion_reasons"]
    ]
    quality_slices = {
        "qualified": [q for q in diagnostic_queries if q["quality"]["qualified"]],
        "unqualified": [
            q for q in diagnostic_queries if not q["quality"]["qualified"]
        ],
    }
    quality_metrics = {
        name: _slice_summary(slice_queries, thresholds)
        for name, slice_queries in quality_slices.items()
    }
    resolution_metrics = _group_summaries(
        [
            dict(q, resolution_bin=q["quality"]["resolution_bin"])
            for q in diagnostic_queries
        ],
        "resolution_bin",
        thresholds,
    )

    metrics = _slice_summary(primary_queries, thresholds)
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "artifacts": {
            "bank": _artifact(bank_path),
            "corpus_manifest": _artifact(manifest),
            "corpus_masks_sha256": mask_digest.hexdigest(),
            "bank_manifest": _artifact(bank_manifest_path),
            "label_overrides": _artifact(label_overrides_path),
        },
        "config": {
            "representation": _text(getattr(bank, "representation", None)),
            "include_families": sorted(included_families),
            "exclude_families": sorted(excluded_families),
            "exclude_overlap": bool(exclude_overlap),
            "allow_unbound_bank_manifest": bool(allow_unbound_bank_manifest),
            "positive_only": bool(positive_only),
            "include_suspect": bool(include_suspect),
            "qualified_only": bool(qualified_only),
            "quality": asdict(quality_cfg),
            "thresholds": thresholds,
        },
        "bank": {
            "memory_count": count,
            "active_memory_count": int(np.count_nonzero(active)),
            "active_family_counts": {
                family: sum(
                    bool(active[index]) and memory["family"] == family
                    for index, memory in enumerate(memories)
                )
                for family in sorted(
                    {m["family"] for i, m in enumerate(memories) if active[i]}
                )
            },
        },
        "leakage": {
            "primary_evaluation_source_groups": sorted(primary_groups),
            "active_bank_source_groups": sorted(active_bank_groups),
            "overlapping_source_groups": overlapping_groups,
            "primary_evaluation_source_group_labels": sorted(
                primary_group_labels
            ),
            "active_bank_source_group_labels": sorted(
                active_bank_group_labels
            ),
            "policy": "exclude_per_query" if exclude_overlap else "fail",
        },
        "counts": {
            "manifest_rows": len(rows),
            "override_excluded": override_excluded,
            "evaluated_queries": len(query_results),
            "primary_queries": len(primary_queries),
            "primary_label_counts": primary_label_counts,
            "suspect_excluded_from_primary": suspect_excluded_count,
            "quality_excluded_from_primary": quality_excluded_count,
            "unscored_queries": unscored_count,
            "primary_unscored_queries": primary_unscored_count,
        },
        "thresholds": thresholds,
        "auc": metrics["auc"],
        "metrics": metrics,
        "per_clip": per_clip,
        "per_source_group": per_source_group,
        "negative_slice_metrics": negative_slice_metrics,
        "macro": {
            "clip": _macro_summary(per_clip, thresholds),
            "source_group": _macro_summary(per_source_group, thresholds),
        },
        "quality_metrics": quality_metrics,
        "resolution_bin_metrics": resolution_metrics,
        "warnings": warnings,
        "queries": query_results,
    }
    return _jsonable(report)


# Short alias for programmatic callers and tests.
evaluate = evaluate_bank


def write_query_csv(
    queries: Sequence[Mapping[str, Any]], path: str | os.PathLike[str]
) -> None:
    """Write a flat, analysis-friendly version of per-query JSON results."""

    fieldnames = [
        "mask_path",
        "mask_sha256",
        "clip_id",
        "label",
        "original_label",
        "label_override_reason",
        "domain",
        "source_group",
        *QUERY_METADATA_FIELDS,
        "suspect",
        "primary",
        "primary_exclusion_reasons",
        "row",
        "frame",
        "score",
        "raw_cosine",
        "verdict",
        "unscored_reason",
        "overlap_memory_count",
        "overlap_excluded",
        "winner_index",
        "winner_memory_id",
        "winner_family",
        "winner_source",
        "winner_source_group",
        "winner_source_groups",
        "winner_pose",
        "winner_metadata",
        "quality_image_width",
        "quality_image_height",
        "quality_bbox_x",
        "quality_bbox_y",
        "quality_bbox_width",
        "quality_bbox_height",
        "quality_bbox_longest_side",
        "quality_area",
        "quality_component_count",
        "quality_largest_component_fraction",
        "quality_fill_ratio",
        "quality_touches_border",
        "quality_border_touches",
        "quality_resolution_bin",
        "quality_qualified",
        "quality_qualification_reasons",
    ]
    destination = assert_safe_output_path(
        path, role="bank evaluation query output"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for query in queries:
            quality = query["quality"]
            row = {key: query.get(key) for key in fieldnames}
            for key in (
                "primary_exclusion_reasons",
                "winner_source_groups",
                "winner_pose",
                "winner_metadata",
            ):
                row[key] = json.dumps(query.get(key), sort_keys=True)
            for key in (
                "image_width",
                "image_height",
                "bbox_x",
                "bbox_y",
                "bbox_width",
                "bbox_height",
                "bbox_longest_side",
                "area",
                "component_count",
                "largest_component_fraction",
                "fill_ratio",
                "touches_border",
                "resolution_bin",
                "qualified",
                "qualification_reasons",
            ):
                value = quality.get(key)
                if key == "qualification_reasons":
                    value = json.dumps(value)
                row[f"quality_{key}"] = value
            row["quality_border_touches"] = json.dumps(
                quality.get("border_touches"), sort_keys=True
            )
            writer.writerow(row)


__all__ = [
    "EvaluationError",
    "evaluate",
    "evaluate_bank",
    "load_bank_manifest",
    "load_label_overrides",
    "roc_auc",
    "sha256_file",
    "validate_bank_manifest_binding",
    "write_query_csv",
]
