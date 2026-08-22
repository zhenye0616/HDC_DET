"""Leakage-safe construction and evaluation of boundary-descriptor candidates.

This module is an offline ablation path.  Its artifact is deliberately *not* a
runtime :class:`hdc_det.hdc.Bank`, and none of its functions alter the live
matching behavior.  Construction accepts clean render sweeps plus optional
reviewed Shahed-136 positive masks.  Evaluation accepts only a verified frozen
corpus and reports both max-over-memory retrieval and metadata-aware consensus.

Every output path is explicit, must be new, and is published atomically.  The
runtime ``data/bank.npz`` path is always refused.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image

from hdc_det import paths
from hdc_det.asset_registry import (
    load_positive_mesh_index,
    validate_positive_mesh_binding,
)
from hdc_det.bank_builder import (
    TARGET_CLASS_ID,
    assign_source_poses,
    dedupe_with_aliases,
    load_renders,
    load_source_manifest,
    validate_unique_memory_ids,
)
from hdc_det.bank_evaluator import roc_auc
from hdc_det.consensus import ConsensusConfig, score_consensus
from hdc_det.eval_corpus import sha256_file, verify_frozen_corpus
from hdc_det.mask_quality import QualityConfig, analyze_mask
from hdc_det.output_safety import assert_safe_output_paths
from hdc_det.positive_validation import validate_clean_render_manifest
from hdc_det.render_provenance import (
    RenderSweepProvenance,
    validate_render_sweep,
)
from hdc_det.shape_descriptor import (
    DESCRIPTOR_DIM,
    DESCRIPTOR_VERSION,
    DescriptorConfig,
    describe_mask,
)


SCHEMA_VERSION = 2
ARTIFACT_TYPE = "shahed136_boundary_descriptor_ablation"
METADATA_HASH_VERSION = "canonical-json-fields-v1"
RENDER_SET_FIELDS = (
    "renders_dir",
    "mesh_id",
    "mesh_lineage",
    "asset_id",
    "status",
    "accepted",
)
INVALID_LINEAGES = frozenset({
    "", "unknown", "none", "n/a", "na", "tbd", "pending", "unreviewed",
    "unspecified", "not_applicable", "legacy_mesh", "default",
})
METADATA_FIELDS = (
    "memory_id",
    "family",
    "class_id",
    "variant",
    "asset_id",
    "source_group",
    "split",
    "mesh_id",
    "mesh_lineage",
    "accepted",
    "quality",
    "pose_confidence",
    "parent_id",
    "aug_mode",
    "source",
    "mask_path",
    "source_file_sha256",
    "yaw_deg",
    "pitch_deg",
    "roll_deg",
    "pose_source",
    "render_set_status",
    "render_manifest_sha256",
    "render_config_sha256",
    "render_config_file_sha256",
    "model_sha256",
    "pose_convention",
    "descriptor_sha256",
    "alias_count",
    "alias_memory_ids",
)
SIDECAR_FIELDS = ("index", *METADATA_FIELDS, "artifact_sha256")
QUERY_FIELDS = (
    "sample_id",
    "mask_path",
    "mask_sha256",
    "clip_id",
    "source_id",
    "source_group",
    "label",
    "split",
    "domain",
    "negative_kind",
    "object_class",
    "junk_type",
    "quality_qualified",
    "quality_bbox_longest_side",
    "quality_component_count",
    "quality_largest_component_fraction",
    "unscored_reason",
    "max_score",
    "max_index",
    "max_memory_id",
    "max_family",
    "max_mesh_id",
    "max_mesh_lineage",
    "max_source_group",
    "consensus_available",
    "consensus_score",
    "consensus_gap",
    "isolated_spike",
    "consensus_unavailable_reason",
    "pose_support_count",
    "pose_support_score",
    "pose_support_reason",
    "lineage_support_count",
    "lineage_support_score",
    "lineage_support_reason",
    "topk_mean_score",
    "topk_indices_json",
    "topk_lineages_json",
)


@dataclass(frozen=True)
class DescriptorRenderSet:
    renders_dir: Path
    mesh_id: str
    mesh_lineage: str
    asset_id: str
    status: str
    line_number: int
    provenance: RenderSweepProvenance


@dataclass(frozen=True)
class DescriptorArtifact:
    path: Path
    descriptors: np.ndarray
    poses: np.ndarray
    metadata: dict[str, np.ndarray]
    config: dict[str, Any]


def _stable_json(value: Any, *, indent: int | None = None) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=None if indent is not None else (",", ":"),
        indent=indent,
        ensure_ascii=True,
        allow_nan=False,
    )


def _hash_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _hash_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    return _hash_bytes(array.tobytes(order="C"))


def _canonical_metadata(metadata: Mapping[str, np.ndarray]) -> dict[str, list[Any]]:
    """Return the complete metadata table in a stable, type-normalized form.

    Hashing raw NumPy unicode bytes would make the digest depend on string
    storage width.  Canonical JSON binds the metadata values that consumers
    actually use, independent of the container's incidental dtype widths.
    Schema v2 deliberately rejects extra metadata arrays so no unbound values
    can silently influence a future consumer.
    """

    expected = set(METADATA_FIELDS)
    actual = set(metadata)
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        details = []
        if missing:
            details.append("missing " + ", ".join(sorted(missing)))
        if extra:
            details.append("unbound extra " + ", ".join(sorted(extra)))
        raise ValueError("descriptor metadata fields mismatch: " + "; ".join(details))

    canonical: dict[str, list[Any]] = {}
    for field in METADATA_FIELDS:
        values = np.asarray(metadata[field])
        if values.ndim != 1:
            raise ValueError(f"metadata {field!r} must be one-dimensional")
        if field == "alias_count":
            canonical[field] = [int(value) for value in values.tolist()]
        else:
            canonical[field] = [str(value) for value in values.tolist()]
    return canonical


def _hash_metadata(metadata: Mapping[str, np.ndarray]) -> str:
    return _hash_bytes(_stable_json(_canonical_metadata(metadata)).encode("utf-8"))


def _parse_bool(value: str, *, location: str) -> bool:
    normalized = value.strip().casefold()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise ValueError(
        f"{location}: accepted must be an explicit true/false value, "
        f"got {value!r}"
    )


def _live_bank_path() -> Path:
    return Path(paths.BANK_PATH).expanduser().resolve()


def _refuse_live_bank(path: os.PathLike[str] | str, *, role: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if resolved == _live_bank_path():
        raise ValueError(f"{role} refuses the live bank path: {resolved}")
    return resolved


def _new_outputs(*outputs: Path, inputs: Iterable[Path] = ()) -> None:
    if len(outputs) != len(set(outputs)):
        raise ValueError("output paths must be distinct")
    input_paths = tuple(path.resolve() for path in inputs)
    assert_safe_output_paths(
        outputs,
        role="descriptor candidate/evaluation output",
        protected_artifacts=input_paths,
    )
    input_set = set(input_paths)
    collisions = set(outputs) & input_set
    if collisions:
        raise ValueError(
            "output path collides with input: "
            + ", ".join(str(path) for path in sorted(collisions))
        )
    existing = [path for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(
            "descriptor ablation never overwrites outputs: "
            + ", ".join(str(path) for path in existing)
        )


def _temporary(path: Path) -> Path:
    return path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")


def _load_mask(path: os.PathLike[str] | str) -> np.ndarray:
    with Image.open(path) as image:
        if "A" in image.getbands():
            pixels = np.asarray(image.getchannel("A"))
        else:
            pixels = np.asarray(image.convert("L"))
    return pixels != 0


def _check_clean_render_manifest(path: Path) -> None:
    """Backward-compatible wrapper around the shared positive validator."""

    validate_clean_render_manifest(path)


def load_descriptor_render_sets(
    manifest_path: os.PathLike[str] | str,
    *,
    asset_registry: os.PathLike[str] | str | None = None,
) -> tuple[list[DescriptorRenderSet], dict[str, int]]:
    """Load one or more audited clean render sets.

    Unlike the production multi-geometry builder, a one-lineage input is
    allowed because max-score ablations are still meaningful.  Consensus will
    then be explicitly unavailable rather than simulated.
    """

    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"render-set manifest not found: {path}")
    registry_path = (
        Path(asset_registry).expanduser().resolve()
        if asset_registry is not None
        else path.parent / "assets.csv"
    )
    _registry_path, positive_meshes = load_positive_mesh_index(registry_path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = set(RENDER_SET_FIELDS) - set(fieldnames)
        if missing:
            raise ValueError(
                f"{path}: missing render-set columns: "
                + ", ".join(sorted(missing))
            )
        rows = list(reader)

    accepted: list[DescriptorRenderSet] = []
    counts = {"rows": len(rows), "accepted": 0, "rejected": 0}
    mesh_ids: set[str] = set()
    directories: set[Path] = set()
    asset_lineages: dict[str, str] = {}
    model_hash_lineages: dict[str, str] = {}
    for line_number, raw in enumerate(rows, start=2):
        row = {key: (value or "").strip() for key, value in raw.items()}
        location = f"{path}:{line_number}"
        if not _parse_bool(row["accepted"], location=location):
            counts["rejected"] += 1
            continue
        missing_values = [field for field in RENDER_SET_FIELDS[:-1] if not row[field]]
        if missing_values:
            raise ValueError(
                f"{location}: accepted render set is missing "
                + ", ".join(missing_values)
            )
        if row.get("class_id"):
            class_id = "_".join(row["class_id"].lower().replace("-", "_").split())
            if class_id != TARGET_CLASS_ID:
                raise ValueError(
                    f"{location}: memory class must be {TARGET_CLASS_ID!r}"
                )
        lineage_key = row["mesh_lineage"].casefold()
        if lineage_key in INVALID_LINEAGES:
            raise ValueError(
                f"{location}: mesh_lineage must be an audited identity"
            )
        mesh_key = row["mesh_id"].casefold()
        if mesh_key in mesh_ids:
            raise ValueError(f"{location}: duplicate mesh_id {row['mesh_id']!r}")
        mesh_ids.add(mesh_key)
        asset_key = row["asset_id"].casefold()
        prior_lineage = asset_lineages.get(asset_key)
        if prior_lineage is not None and prior_lineage != lineage_key:
            raise ValueError(
                f"{location}: one asset_id cannot claim independent lineages"
            )
        asset_lineages[asset_key] = lineage_key

        raw_dir = Path(row["renders_dir"]).expanduser()
        directory = (raw_dir if raw_dir.is_absolute() else path.parent / raw_dir).resolve()
        if directory in directories:
            raise ValueError(f"{location}: duplicate render directory {directory}")
        directories.add(directory)
        render_manifest = directory / "manifest.csv"
        if not render_manifest.is_file():
            raise FileNotFoundError(f"{location}: missing {render_manifest}")
        _check_clean_render_manifest(render_manifest)
        provenance = validate_render_sweep(
            directory,
            expected_mesh_id=row["mesh_id"],
            expected_mesh_lineage=row["mesh_lineage"],
            expected_asset_id=row["asset_id"],
        )
        validate_positive_mesh_binding(
            positive_meshes,
            asset_id=row["asset_id"],
            mesh_lineage=row["mesh_lineage"],
            model_sha256=provenance.model_sha256,
            location=location,
        )
        prior_hash_lineage = model_hash_lineages.get(provenance.model_sha256)
        if prior_hash_lineage is not None and prior_hash_lineage != lineage_key:
            raise ValueError(
                f"{location}: identical model bytes claim independent mesh "
                "lineages"
            )
        model_hash_lineages[provenance.model_sha256] = lineage_key
        accepted.append(DescriptorRenderSet(
            renders_dir=directory,
            mesh_id=row["mesh_id"],
            mesh_lineage=row["mesh_lineage"],
            asset_id=row["asset_id"],
            status=row["status"],
            line_number=line_number,
            provenance=provenance,
        ))
        counts["accepted"] += 1
    if not accepted:
        raise ValueError("render-set manifest has no accepted clean render sets")
    return accepted, counts


def _guard_source_manifest(path: Path) -> None:
    """Fail closed when an included row carries negative/augmentation flags."""

    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    for line_number, raw in enumerate(rows, start=2):
        row = {key: (value or "").strip() for key, value in raw.items()}
        location = f"{path}:{line_number}"
        accepted = _parse_bool(row.get("accepted", ""), location=location)
        if not accepted or row.get("split", "").casefold() not in {"bank", "train"}:
            continue
        if row.get("aug_mode") or row.get("family", "").casefold() == "render_aug":
            raise ValueError(f"{location}: augmented memories are forbidden")
        label = row.get("label", "").casefold()
        if label in {"confuser", "negative", "neg", "background", "0"}:
            raise ValueError(f"{location}: negative samples cannot be memories")
        if row.get("negative_kind") or row.get("junk_type"):
            raise ValueError(f"{location}: negative samples cannot be memories")
        role = row.get("memory_role", row.get("role", "")).casefold()
        if role in {"negative", "confuser", "evaluation", "eval", "test"}:
            raise ValueError(f"{location}: non-positive role cannot be a memory")


def _record_metadata(records: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    metadata: dict[str, np.ndarray] = {}
    for field in METADATA_FIELDS:
        if field == "alias_count":
            metadata[field] = np.asarray(
                [int(record.get(field, 0)) for record in records], dtype=np.int32
            )
        else:
            metadata[field] = np.asarray(
                [str(record.get(field, "")) for record in records], dtype=np.str_
            )
    return metadata


def _write_npz(
    path: Path,
    descriptors: np.ndarray,
    poses: np.ndarray,
    metadata: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
) -> None:
    payload: dict[str, np.ndarray] = {
        "descriptors": np.asarray(descriptors, dtype=np.float32),
        "poses": np.asarray(poses, dtype=np.float32),
        "config_json": np.asarray(_stable_json(config), dtype=np.str_),
    }
    payload.update({f"metadata__{key}": np.asarray(value) for key, value in metadata.items()})
    with path.open("wb") as handle:
        np.savez_compressed(handle, **payload)


def load_descriptor_artifact(
    artifact_path: os.PathLike[str] | str,
) -> DescriptorArtifact:
    path = _refuse_live_bank(artifact_path, role="descriptor artifact loader")
    if not path.is_file():
        raise FileNotFoundError(f"descriptor artifact not found: {path}")
    with np.load(path, allow_pickle=False) as payload:
        required = {"descriptors", "poses", "config_json"}
        missing = required - set(payload.files)
        if missing:
            raise ValueError(
                "not a descriptor ablation artifact; missing "
                + ", ".join(sorted(missing))
            )
        descriptors = np.asarray(payload["descriptors"], dtype=np.float32)
        poses = np.asarray(payload["poses"], dtype=np.float32)
        config = json.loads(str(np.asarray(payload["config_json"]).item()))
        metadata = {
            key.removeprefix("metadata__"): np.asarray(payload[key])
            for key in payload.files
            if key.startswith("metadata__")
        }
    if config.get("artifact_type") != ARTIFACT_TYPE:
        raise ValueError("artifact_type is not a boundary-descriptor ablation")
    schema_version = config.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        if schema_version == 1:
            raise ValueError(
                "legacy descriptor artifact schema 1 lacks pose/metadata "
                "integrity bindings; preserve it as history and rebuild a "
                "schema 2 candidate"
            )
        raise ValueError(
            f"descriptor artifact schema {schema_version!r} is unsupported"
        )
    if config.get("descriptor_version") != DESCRIPTOR_VERSION:
        raise ValueError("descriptor version is unsupported")
    if descriptors.ndim != 2 or descriptors.shape[1] != DESCRIPTOR_DIM:
        raise ValueError(
            f"descriptor matrix must have shape (n, {DESCRIPTOR_DIM})"
        )
    count = len(descriptors)
    if count == 0 or poses.shape != (count, 3):
        raise ValueError("artifact poses do not align with descriptor memories")
    if not np.isfinite(descriptors).all() or not np.isfinite(poses).all():
        raise ValueError("artifact arrays must contain finite values")
    norms = np.linalg.norm(descriptors, axis=1)
    if not np.allclose(norms, 1.0, atol=2e-5):
        raise ValueError("artifact descriptors are not unit normalized")
    for field in METADATA_FIELDS:
        values = metadata.get(field)
        if values is None or values.ndim != 1 or len(values) != count:
            raise ValueError(f"metadata {field!r} must align with memories")
    # Also rejects extra, unbound metadata arrays.
    canonical_metadata = _canonical_metadata(metadata)
    if config.get("memory_count") != count:
        raise ValueError("artifact memory_count does not match stored memories")
    expected_matrix_hash = config.get("descriptor_matrix_sha256")
    if expected_matrix_hash != _hash_array(descriptors.astype("<f4", copy=False)):
        raise ValueError("descriptor matrix hash mismatch")
    expected_pose_hash = config.get("pose_matrix_sha256")
    if expected_pose_hash != _hash_array(poses.astype("<f4", copy=False)):
        raise ValueError("pose matrix hash mismatch")
    if config.get("metadata_hash_version") != METADATA_HASH_VERSION:
        raise ValueError("descriptor metadata hash version is unsupported")
    expected_metadata_hash = config.get("metadata_sha256")
    actual_metadata_hash = _hash_bytes(
        _stable_json(canonical_metadata).encode("utf-8")
    )
    if expected_metadata_hash != actual_metadata_hash:
        raise ValueError("descriptor metadata hash mismatch")
    for index, (family_value, group_value) in enumerate(zip(
        metadata["family"], metadata["source_group"]
    )):
        if (
            str(family_value).strip().casefold() != "render"
            and not str(group_value).strip()
        ):
            memory_id = str(metadata["memory_id"][index])
            raise ValueError(
                f"non-render descriptor memory {memory_id!r} is missing "
                "source_group"
            )
    for index, expected in enumerate(metadata["descriptor_sha256"]):
        actual = _hash_array(descriptors[index].astype("<f4", copy=False))
        if str(expected) != actual:
            raise ValueError(
                f"descriptor row {index} hash mismatch with metadata"
            )
    return DescriptorArtifact(path, descriptors, poses, metadata, config)


def canonical_source_group_id(value: Any) -> str:
    """Return the comparison identity for one source-group label."""

    return str(value).strip().casefold()


def validated_memory_source_groups(
    artifact: DescriptorArtifact,
) -> set[str]:
    """Return real/drawing memory groups subject to leakage checks.

    Only rows whose bound ``family`` value is exactly ``render`` are exempt.
    A non-render row cannot escape the check by naming its source group
    ``render:*`` and cannot omit its group.
    """

    groups: set[str] = set()
    for index, (family_value, group_value) in enumerate(zip(
        artifact.metadata["family"], artifact.metadata["source_group"]
    )):
        family = str(family_value).strip().casefold()
        group = canonical_source_group_id(group_value)
        if family == "render":
            continue
        if not group:
            memory_id = str(artifact.metadata["memory_id"][index])
            raise ValueError(
                f"non-render descriptor memory {memory_id!r} is missing "
                "source_group"
            )
        groups.add(group)
    return groups


def validated_corpus_source_groups(
    rows: Sequence[Mapping[str, Any]],
) -> set[str]:
    """Return evaluation source groups, failing closed on missing lineage."""

    groups: set[str] = set()
    for index, row in enumerate(rows, start=2):
        group = canonical_source_group_id(row.get("source_group", ""))
        if not group:
            sample = str(row.get("sample_id", "")).strip() or f"line {index}"
            raise ValueError(
                f"evaluation sample {sample!r} is missing source_group"
            )
        groups.add(group)
    return groups


def build_descriptor_candidate(
    render_set_manifest: os.PathLike[str] | str,
    *,
    artifact_out: os.PathLike[str] | str,
    sidecar_out: os.PathLike[str] | str,
    report_out: os.PathLike[str] | str,
    source_manifest: os.PathLike[str] | str | None = None,
    asset_registry: os.PathLike[str] | str | None = None,
    descriptor_config: DescriptorConfig | None = None,
) -> tuple[Path, Path, Path]:
    """Build a clean, non-runtime descriptor candidate and bound sidecars."""

    artifact_path = _refuse_live_bank(artifact_out, role="descriptor build")
    sidecar_path = Path(sidecar_out).expanduser().resolve()
    report_path = Path(report_out).expanduser().resolve()
    render_manifest_path = Path(render_set_manifest).expanduser().resolve()
    asset_registry_path = (
        Path(asset_registry).expanduser().resolve()
        if asset_registry is not None
        else render_manifest_path.parent / "assets.csv"
    )
    source_path = (
        None if source_manifest is None
        else Path(source_manifest).expanduser().resolve()
    )
    inputs = [render_manifest_path, asset_registry_path] + (
        [] if source_path is None else [source_path]
    )
    _new_outputs(artifact_path, sidecar_path, report_path, inputs=inputs)
    cfg = descriptor_config or DescriptorConfig()

    render_sets, render_counts = load_descriptor_render_sets(
        render_manifest_path,
        asset_registry=asset_registry_path,
    )
    descriptors: list[np.ndarray] = []
    poses: list[tuple[float, float, float]] = []
    records: list[dict[str, Any]] = []
    render_features: list[np.ndarray] = []
    render_poses: list[tuple[float, float, float]] = []
    render_reports: list[dict[str, Any]] = []

    for render_set in render_sets:
        render_csv = render_set.renders_dir / "manifest.csv"
        features, loaded_poses, masks, loaded_records = load_renders(
            render_set.renders_dir, mesh_id=render_set.mesh_id
        )
        for record in loaded_records:
            if record.get("family") != "render" or record.get("aug_mode"):
                raise ValueError("degraded render entered descriptor candidate")
            record.update({
                "asset_id": render_set.asset_id,
                "mesh_lineage": render_set.mesh_lineage,
                "render_set_status": render_set.status,
                "render_manifest_sha256": render_set.provenance.manifest_sha256,
                "render_config_sha256": render_set.provenance.config_sha256,
                "render_config_file_sha256": (
                    render_set.provenance.config_file_sha256
                ),
                "model_sha256": render_set.provenance.model_sha256,
                "pose_convention": render_set.provenance.pose_convention,
            })
        matrix = np.stack(features).astype(np.float32)
        kept, aliases = dedupe_with_aliases(matrix, loaded_records)
        for retained, alias_group in zip(kept, aliases):
            mask, pose, record = masks[retained]
            descriptor = describe_mask(mask, cfg)
            if descriptor is None:
                raise ValueError(f"empty render mask: {record['mask_path']}")
            record["descriptor_sha256"] = _hash_array(
                descriptor.astype("<f4", copy=False)
            )
            record["alias_count"] = len(alias_group)
            record["alias_memory_ids"] = _stable_json([
                str(alias.get("memory_id", "")) for alias in alias_group
            ])
            descriptors.append(descriptor)
            poses.append(pose)
            records.append(record)
            render_features.append(features[retained])
            render_poses.append(loaded_poses[retained])
        render_reports.append({
            "mesh_id": render_set.mesh_id,
            "mesh_lineage": render_set.mesh_lineage,
            "asset_id": render_set.asset_id,
            "renders_dir": str(render_set.renders_dir),
            "render_manifest_sha256": render_set.provenance.manifest_sha256,
            "render_config_path": str(render_set.provenance.config_path),
            "render_config_file_sha256": (
                render_set.provenance.config_file_sha256
            ),
            "render_config_sha256": render_set.provenance.config_sha256,
            "model_sha256": render_set.provenance.model_sha256,
            "pose_convention": render_set.provenance.pose_convention,
            "alignment_deg": list(render_set.provenance.alignment_deg),
            "grid_steps": list(render_set.provenance.grid_steps),
            "resolution": render_set.provenance.resolution,
            "render_count": render_set.provenance.render_count,
            "blender_version": render_set.provenance.blender_version,
            "loaded": len(features),
            "retained": len(kept),
            "deduped_within_mesh": len(features) - len(kept),
        })

    source_counts = {
        "rows": 0, "included": 0, "rejected": 0,
        "wrong_class": 0, "non_bank_split": 0,
    }
    if source_path is not None:
        if not source_path.is_file():
            raise FileNotFoundError(f"source manifest not found: {source_path}")
        _guard_source_manifest(source_path)
        source_features, source_records, source_counts = load_source_manifest(
            source_path,
            asset_registry=asset_registry_path,
            allow_ablation_only=True,
        )
        source_poses = assign_source_poses(
            source_features, source_records, render_features, render_poses
        )
        for feature, record, pose in zip(source_features, source_records, source_poses):
            if record.get("class_id") != TARGET_CLASS_ID:
                raise ValueError("non-Shahed-136 memory entered descriptor candidate")
            if record.get("family") not in {"real", "drawing"}:
                raise ValueError("only reviewed real/drawing positives are memories")
            if record.get("aug_mode"):
                raise ValueError("degraded positive entered descriptor candidate")
            descriptor = describe_mask(_load_mask(record["mask_path"]), cfg)
            if descriptor is None:
                raise ValueError(f"empty positive mask: {record['mask_path']}")
            record.update({
                "mesh_lineage": "",
                "render_set_status": "",
                "render_manifest_sha256": "",
                "render_config_sha256": "",
                "render_config_file_sha256": "",
                "model_sha256": "",
                "pose_convention": "",
                "descriptor_sha256": _hash_array(
                    descriptor.astype("<f4", copy=False)
                ),
                "alias_count": 0,
                "alias_memory_ids": "[]",
            })
            descriptors.append(descriptor)
            poses.append(pose)
            records.append(record)

    validate_unique_memory_ids(records)
    descriptor_matrix = np.stack(descriptors).astype(np.float32)
    pose_matrix = np.asarray(poses, dtype=np.float32)
    metadata = _record_metadata(records)
    matrix_hash = _hash_array(descriptor_matrix.astype("<f4", copy=False))
    pose_hash = _hash_array(pose_matrix.astype("<f4", copy=False))
    metadata_hash = _hash_metadata(metadata)
    lineages = sorted({item.mesh_lineage for item in render_sets}, key=str.casefold)
    build_config = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": ARTIFACT_TYPE,
        "target_class_id": TARGET_CLASS_ID,
        "descriptor_version": DESCRIPTOR_VERSION,
        "descriptor_dim": DESCRIPTOR_DIM,
        "descriptor_config": asdict(cfg),
        "descriptor_matrix_sha256": matrix_hash,
        "pose_matrix_sha256": pose_hash,
        "metadata_hash_version": METADATA_HASH_VERSION,
        "metadata_sha256": metadata_hash,
        "clean": True,
        "include_aug": False,
        "memory_count": len(records),
        "render_set_manifest_sha256": sha256_file(render_manifest_path),
        "asset_registry_sha256": sha256_file(asset_registry_path),
        "source_manifest_sha256": (
            "" if source_path is None else sha256_file(source_path)
        ),
        "mesh_lineages": lineages,
        "render_sweep_bindings": [
            {
                "mesh_id": item.mesh_id,
                "mesh_lineage": item.mesh_lineage,
                "asset_id": item.asset_id,
                "manifest_sha256": item.provenance.manifest_sha256,
                "config_file_sha256": item.provenance.config_file_sha256,
                "config_sha256": item.provenance.config_sha256,
                "model_sha256": item.provenance.model_sha256,
                "pose_convention": item.provenance.pose_convention,
            }
            for item in render_sets
        ],
        "consensus_capable": len(lineages) >= 2,
        "dedupe_strategy": "within-mesh-filled-cosine-v1",
    }

    for output in (artifact_path, sidecar_path, report_path):
        output.parent.mkdir(parents=True, exist_ok=True)
    temporary_artifact = _temporary(artifact_path)
    temporary_sidecar = _temporary(sidecar_path)
    temporary_report = _temporary(report_path)
    try:
        _write_npz(
            temporary_artifact, descriptor_matrix, pose_matrix, metadata, build_config
        )
        loaded = load_descriptor_artifact(temporary_artifact)
        if not np.array_equal(loaded.descriptors, descriptor_matrix):
            raise RuntimeError("saved descriptor matrix failed round-trip")
        artifact_hash = sha256_file(temporary_artifact)

        with temporary_sidecar.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=SIDECAR_FIELDS)
            writer.writeheader()
            for index, record in enumerate(records):
                row = {field: record.get(field, "") for field in METADATA_FIELDS}
                row.update({"index": index, "artifact_sha256": artifact_hash})
                writer.writerow(row)
        sidecar_hash = sha256_file(temporary_sidecar)
        report = {
            "schema_version": SCHEMA_VERSION,
            "artifact_type": f"{ARTIFACT_TYPE}_build_report",
            "build_config": build_config,
            "inputs": {
                "render_set_manifest": {
                    "path": str(render_manifest_path),
                    "sha256": sha256_file(render_manifest_path),
                    "counts": render_counts,
                },
                "asset_registry": {
                    "path": str(asset_registry_path),
                    "sha256": sha256_file(asset_registry_path),
                },
                "source_manifest": None if source_path is None else {
                    "path": str(source_path),
                    "sha256": sha256_file(source_path),
                    "counts": source_counts,
                },
                "render_sets": render_reports,
            },
            "memory_counts": {
                "total": len(records),
                "render": sum(record["family"] == "render" for record in records),
                "reviewed_positive": sum(
                    record["family"] in {"real", "drawing"} for record in records
                ),
                "negative": 0,
                "augmented": 0,
                "by_lineage": {
                    lineage: sum(record.get("mesh_lineage") == lineage for record in records)
                    for lineage in lineages
                },
            },
            "outputs": {
                "artifact": {
                    "path": str(artifact_path), "sha256": artifact_hash,
                },
                "sidecar": {
                    "path": str(sidecar_path), "sha256": sidecar_hash,
                },
                "report": {"path": str(report_path)},
            },
            "self_verification": {
                "status": "passed",
                "artifact_round_trip": True,
                "live_bank_untouched": True,
            },
        }
        temporary_report.write_text(
            _stable_json(report, indent=2) + "\n", encoding="utf-8"
        )
        _new_outputs(artifact_path, sidecar_path, report_path, inputs=inputs)
        os.replace(temporary_artifact, artifact_path)
        os.replace(temporary_sidecar, sidecar_path)
        os.replace(temporary_report, report_path)
    finally:
        for temporary in (temporary_artifact, temporary_sidecar, temporary_report):
            temporary.unlink(missing_ok=True)
    return artifact_path, sidecar_path, report_path


def _score_stats(values: Iterable[float]) -> dict[str, float | int | None]:
    scores = np.asarray(list(values), dtype=np.float64)
    scores = scores[np.isfinite(scores)]
    if not len(scores):
        return {key: None if key != "count" else 0 for key in (
            "count", "min", "p10", "median", "mean", "p90", "max"
        )}
    return {
        "count": int(len(scores)),
        "min": float(np.min(scores)),
        "p10": float(np.quantile(scores, 0.1)),
        "median": float(np.median(scores)),
        "mean": float(np.mean(scores)),
        "p90": float(np.quantile(scores, 0.9)),
        "max": float(np.max(scores)),
    }


def _operating_point(
    rows: Sequence[Mapping[str, Any]], score_key: str, target_fpr: float,
) -> dict[str, Any]:
    labeled = [row for row in rows if row.get("label") in {"pos", "confuser"}]
    finite_scores = [
        float(row[score_key]) for row in labeled if row.get(score_key) is not None
    ]
    if not finite_scores:
        return {"target_fpr": target_fpr, "available": False}
    candidates = [np.nextafter(max(finite_scores), np.inf), *sorted(set(finite_scores))]
    best: dict[str, Any] | None = None
    for threshold in candidates:
        tp = fp = positives = negatives = 0
        for row in labeled:
            score = row.get(score_key)
            predicted = score is not None and float(score) >= threshold
            if row["label"] == "pos":
                positives += 1
                tp += int(predicted)
            else:
                negatives += 1
                fp += int(predicted)
        fpr = fp / negatives if negatives else 0.0
        recall = tp / positives if positives else 0.0
        if fpr <= target_fpr + 1e-12:
            current = {
                "target_fpr": target_fpr,
                "available": True,
                "threshold": float(threshold),
                "recall": float(recall),
                "false_positive_rate": float(fpr),
                "tp": tp,
                "fp": fp,
                "positive_count": positives,
                "negative_count": negatives,
            }
            if best is None or (recall, -fpr, -float(threshold)) > (
                best["recall"], -best["false_positive_rate"], -best["threshold"]
            ):
                best = current
    assert best is not None
    return best


def _method_summary(
    rows: Sequence[Mapping[str, Any]], score_key: str,
) -> dict[str, Any]:
    labels = [str(row["label"]) for row in rows]
    scored = [row for row in rows if row.get(score_key) is not None]
    unscored = len(rows) - len(scored)
    scores = [float(row[score_key]) for row in scored]
    return {
        "count": len(rows),
        "scored_count": len(scored),
        "unscored_count": unscored,
        "auc": (
            roc_auc(labels, scores) if unscored == 0 else None
        ),
        "available_only_auc": roc_auc(
            [str(row["label"]) for row in scored], scores
        ),
        "scores": _score_stats(scores),
        "scores_by_label": {
            label: _score_stats(
                float(row[score_key])
                for row in scored
                if row["label"] == label
            )
            for label in ("pos", "confuser")
        },
        "descriptive_same_corpus_oracle": {
            "at_1pct_fpr": _operating_point(rows, score_key, 0.01),
            "at_5pct_fpr": _operating_point(rows, score_key, 0.05),
        },
    }


def _evaluation_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    reasons = Counter(
        reason
        for row in rows
        for reason in ([row.get("consensus_unavailable_reason")]
                       if row.get("consensus_unavailable_reason") else [])
    )
    available = [row for row in rows if row.get("consensus_score") is not None]
    return {
        "label_counts": {
            label: sum(row["label"] == label for row in rows)
            for label in ("pos", "confuser")
        },
        "max": _method_summary(rows, "max_score"),
        "consensus": _method_summary(rows, "consensus_score"),
        "consensus_diagnostics": {
            "available_count": len(available),
            "availability_fraction": float(len(available) / len(rows)) if rows else None,
            "isolated_spike_count": sum(
                row.get("isolated_spike") is True for row in available
            ),
            "gap": _score_stats(
                float(row["consensus_gap"])
                for row in available
                if row.get("consensus_gap") is not None
            ),
            "unavailable_reasons": dict(sorted(reasons.items())),
        },
    }


def _write_query_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=QUERY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def evaluate_descriptor_candidate(
    artifact_path: os.PathLike[str] | str,
    frozen_corpus: os.PathLike[str] | str,
    *,
    report_out: os.PathLike[str] | str,
    queries_out: os.PathLike[str] | str,
    consensus_config: ConsensusConfig | None = None,
    quality_config: QualityConfig | None = None,
) -> tuple[Path, Path]:
    """Evaluate max and consensus on a verified, source-held-out corpus."""

    artifact_input = _refuse_live_bank(artifact_path, role="descriptor evaluation")
    corpus_root = Path(frozen_corpus).expanduser().resolve()
    report_path = Path(report_out).expanduser().resolve()
    queries_path = Path(queries_out).expanduser().resolve()
    _new_outputs(report_path, queries_path, inputs=(artifact_input,))

    freeze = verify_frozen_corpus(corpus_root)
    artifact = load_descriptor_artifact(artifact_input)
    manifest_path = corpus_root / "manifest.csv"
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        corpus_rows = list(csv.DictReader(handle))

    memory_groups = validated_memory_source_groups(artifact)
    corpus_groups = validated_corpus_source_groups(corpus_rows)
    overlap = sorted(memory_groups & corpus_groups)
    if overlap:
        raise ValueError(
            "descriptor memory/evaluation source_group overlap: "
            + ", ".join(overlap)
        )

    descriptor_cfg = DescriptorConfig(**artifact.config["descriptor_config"])
    consensus_cfg = consensus_config or ConsensusConfig()
    quality_cfg = quality_config or QualityConfig()
    query_rows: list[dict[str, Any]] = []
    for row in corpus_rows:
        relative = str(row["mask_path"])
        mask_path = (corpus_root / relative).resolve()
        mask = _load_mask(mask_path)
        quality = analyze_mask(mask, quality_cfg)
        descriptor = describe_mask(mask, descriptor_cfg)
        base: dict[str, Any] = {
            key: row.get(key, "") for key in (
                "sample_id", "mask_path", "mask_sha256", "clip_id", "source_id",
                "source_group", "label", "split", "domain", "negative_kind",
                "object_class", "junk_type",
            )
        }
        base.update({
            "quality_qualified": bool(quality["qualified"]),
            "quality_bbox_longest_side": quality["bbox_longest_side"],
            "quality_component_count": quality["component_count"],
            "quality_largest_component_fraction": quality["largest_component_fraction"],
            "unscored_reason": "",
        })
        if descriptor is None:
            base.update({
                "unscored_reason": "empty_mask",
                "max_score": None,
                "consensus_available": False,
                "consensus_score": None,
                "consensus_unavailable_reason": "empty_mask",
            })
            query_rows.append(base)
            continue

        similarities = artifact.descriptors @ descriptor
        consensus = score_consensus(
            similarities,
            poses=artifact.poses,
            metadata=artifact.metadata,
            config=consensus_cfg,
        )
        winner = consensus.max_index
        unavailable_reason = "; ".join(consensus.unavailable_reasons)
        base.update({
            "max_score": consensus.max_score,
            "max_index": winner,
            "max_memory_id": str(artifact.metadata["memory_id"][winner]),
            "max_family": str(artifact.metadata["family"][winner]),
            "max_mesh_id": str(artifact.metadata["mesh_id"][winner]),
            "max_mesh_lineage": str(artifact.metadata["mesh_lineage"][winner]),
            "max_source_group": str(artifact.metadata["source_group"][winner]),
            "consensus_available": consensus.available,
            "consensus_score": consensus.consensus_score,
            "consensus_gap": consensus.consensus_gap,
            "isolated_spike": consensus.isolated_spike,
            "consensus_unavailable_reason": unavailable_reason,
            "pose_support_count": consensus.pose_support.support_count,
            "pose_support_score": consensus.pose_support.score,
            "pose_support_reason": consensus.pose_support.reason or "",
            "lineage_support_count": consensus.lineage_support.support_count,
            "lineage_support_score": consensus.lineage_support.score,
            "lineage_support_reason": consensus.lineage_support.reason or "",
            "topk_mean_score": consensus.topk_mean_score,
            "topk_indices_json": _stable_json(consensus.topk_indices),
            "topk_lineages_json": _stable_json(consensus.topk_unique_lineages),
        })
        query_rows.append(base)

    qualified_rows = [row for row in query_rows if row["quality_qualified"]]
    report = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": f"{ARTIFACT_TYPE}_evaluation",
        "inputs": {
            "descriptor_artifact": {
                "path": str(artifact_input),
                "sha256": sha256_file(artifact_input),
                "config": artifact.config,
            },
            "frozen_corpus": {
                "path": str(corpus_root),
                "manifest_sha256": sha256_file(manifest_path),
                "verification": freeze,
            },
        },
        "leakage_check": {
            "status": "passed",
            "memory_source_groups": sorted(memory_groups),
            "corpus_source_groups": sorted(corpus_groups),
            "overlap": [],
        },
        "configs": {
            "descriptor": asdict(descriptor_cfg),
            "consensus": asdict(consensus_cfg),
            "quality": asdict(quality_cfg),
        },
        "population": {
            "all": _evaluation_summary(query_rows),
            "quality_qualified": _evaluation_summary(qualified_rows),
        },
        "notes": {
            "thresholds": (
                "Operating points are descriptive same-corpus oracle values, "
                "not deployable calibrated thresholds."
            ),
            "consensus_unavailable": (
                "Missing consensus is an abstention/rejection and is excluded "
                "from available-only AUC."
            ),
        },
        "outputs": {
            "report": {"path": str(report_path)},
            "queries": {"path": str(queries_path)},
        },
    }

    for output in (report_path, queries_path):
        output.parent.mkdir(parents=True, exist_ok=True)
    temporary_report = _temporary(report_path)
    temporary_queries = _temporary(queries_path)
    try:
        _write_query_rows(temporary_queries, query_rows)
        report["outputs"]["queries"]["sha256"] = sha256_file(temporary_queries)
        temporary_report.write_text(
            _stable_json(report, indent=2) + "\n", encoding="utf-8"
        )
        _new_outputs(report_path, queries_path, inputs=(artifact_input,))
        os.replace(temporary_report, report_path)
        os.replace(temporary_queries, queries_path)
    finally:
        temporary_report.unlink(missing_ok=True)
        temporary_queries.unlink(missing_ok=True)
    return report_path, queries_path


__all__ = [
    "ARTIFACT_TYPE",
    "DescriptorArtifact",
    "DescriptorRenderSet",
    "METADATA_FIELDS",
    "QUERY_FIELDS",
    "RENDER_SET_FIELDS",
    "SCHEMA_VERSION",
    "build_descriptor_candidate",
    "canonical_source_group_id",
    "evaluate_descriptor_candidate",
    "load_descriptor_artifact",
    "load_descriptor_render_sets",
    "validated_corpus_source_groups",
    "validated_memory_source_groups",
]
