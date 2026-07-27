"""Build clean, exact-cosine candidate banks from independent geometries.

This module is deliberately separate from the legacy/live bank builder.  Its
inputs are a reviewed render-set ledger and, optionally, the existing reviewed
real/drawing source ledger.  It never selects an output path implicitly and it
refuses to write the runtime ``data/bank.npz`` artifact.

The important dedupe rule is *within a mesh only*.  An identical silhouette
from two independent mesh lineages is evidence for cross-lineage consensus,
not a duplicate to discard.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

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
from hdc_det.hdc import Bank, CANON, GAMMA
from hdc_det.output_safety import assert_safe_output_paths
from hdc_det.positive_validation import validate_clean_render_manifest
from hdc_det.render_provenance import (
    RenderSweepProvenance,
    validate_render_sweep,
)


SCHEMA_VERSION = 1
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
TEXT_METADATA_FIELDS = (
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
    "canonical_sha256",
    "render_set_status",
    "render_manifest_sha256",
    "render_config_sha256",
    "render_config_file_sha256",
    "model_sha256",
    "pose_convention",
)
SIDECAR_FIELDS = (
    "index",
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
    "canonical_sha256",
    "yaw_deg",
    "pitch_deg",
    "roll_deg",
    "pose_source",
    "render_set_status",
    "renders_dir",
    "render_manifest_sha256",
    "render_config_sha256",
    "render_config_file_sha256",
    "model_sha256",
    "pose_convention",
    "alias_count",
    "alias_memory_ids",
    "alias_mesh_lineages",
    "aliases_json",
    "schema_version",
    "target_class_id",
    "representation",
    "gamma",
    "canon",
    "clean",
    "include_aug",
    "bank_path",
    "bank_sha256",
    "build_config_sha256",
    "render_set_manifest_path",
    "render_set_manifest_sha256",
    "asset_registry_path",
    "asset_registry_sha256",
    "source_manifest_path",
    "source_manifest_sha256",
)


@dataclass(frozen=True)
class RenderSet:
    """One accepted render sweep and its independent-geometry identity."""

    renders_dir: Path
    mesh_id: str
    mesh_lineage: str
    asset_id: str
    status: str
    line_number: int
    provenance: RenderSweepProvenance


def _sha256_file(path: os.PathLike[str] | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_json(value: Any, *, indent: int | None = None) -> str:
    separators = None if indent is not None else (",", ":")
    return json.dumps(
        value,
        sort_keys=True,
        separators=separators,
        indent=indent,
        ensure_ascii=True,
    )


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_stable_json(value).encode("utf-8")).hexdigest()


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


def _canonical_class_id(value: str) -> str:
    return "_".join(
        part
        for part in "".join(
            character.lower() if character.isalnum() else " "
            for character in value.strip()
        ).split()
        if part
    )


def load_render_set_manifest(
    manifest_path: os.PathLike[str] | str,
    *,
    asset_registry: os.PathLike[str] | str | None = None,
) -> tuple[list[RenderSet], dict[str, int]]:
    """Load accepted render sets under fail-closed identity rules.

    Rejected rows remain useful acquisition-ledger entries and do not need
    local files.  Every accepted row must provide complete identity fields and
    an existing ``manifest.csv``.  ``mesh_id`` and resolved render directories
    are unique.  Reusing an asset within one lineage is allowed (for example,
    two conversions of one mesh), but an asset cannot claim two independent
    lineages.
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
        raw_fieldnames = reader.fieldnames or []
        if len(raw_fieldnames) != len(set(raw_fieldnames)):
            repeated = sorted({
                field for field in raw_fieldnames
                if raw_fieldnames.count(field) > 1
            })
            raise ValueError(
                f"{path}: render-set header repeats columns: "
                f"{', '.join(repeated)}"
            )
        fieldnames = set(raw_fieldnames)
        missing = set(RENDER_SET_FIELDS) - fieldnames
        if missing:
            raise ValueError(
                f"{path}: missing required render-set columns: "
                f"{', '.join(sorted(missing))}"
            )
        rows = list(reader)

    accepted_sets: list[RenderSet] = []
    counts = {"rows": len(rows), "accepted": 0, "rejected": 0}
    mesh_ids: dict[str, tuple[int, str]] = {}
    render_dirs: dict[Path, tuple[int, str]] = {}
    asset_lineages: dict[str, tuple[str, int]] = {}
    model_hash_lineages: dict[str, tuple[str, int]] = {}

    for line_number, raw in enumerate(rows, start=2):
        location = f"{path}:{line_number}"
        row = {key: (value or "").strip() for key, value in raw.items()}
        accepted = _parse_bool(row["accepted"], location=location)
        if not accepted:
            counts["rejected"] += 1
            continue

        missing_values = [field for field in RENDER_SET_FIELDS[:-1]
                          if not row[field]]
        if missing_values:
            raise ValueError(
                f"{location}: accepted render set is missing provenance "
                f"values: {', '.join(missing_values)}"
            )

        if "class_id" in fieldnames and row.get("class_id", ""):
            class_id = _canonical_class_id(row["class_id"])
            if class_id != TARGET_CLASS_ID:
                raise ValueError(
                    f"{location}: accepted render set class_id must be "
                    f"{TARGET_CLASS_ID!r}, got {row['class_id']!r}"
                )

        lineage_key = row["mesh_lineage"].casefold()
        if lineage_key in INVALID_LINEAGES:
            raise ValueError(
                f"{location}: accepted mesh_lineage must identify an audited "
                f"geometry lineage, got {row['mesh_lineage']!r}"
            )

        mesh_key = row["mesh_id"].casefold()
        if mesh_key in mesh_ids:
            first_line, first_lineage = mesh_ids[mesh_key]
            raise ValueError(
                f"{location}: duplicate mesh_id {row['mesh_id']!r}; first "
                f"declared at line {first_line} with lineage "
                f"{first_lineage!r}"
            )
        mesh_ids[mesh_key] = (line_number, row["mesh_lineage"])

        asset_key = row["asset_id"].casefold()
        prior_asset = asset_lineages.get(asset_key)
        if prior_asset is not None and prior_asset[0] != lineage_key:
            raise ValueError(
                f"{location}: asset_id {row['asset_id']!r} is assigned to "
                f"multiple mesh lineages (first at line {prior_asset[1]})"
            )
        asset_lineages[asset_key] = (lineage_key, line_number)

        raw_dir = Path(row["renders_dir"]).expanduser()
        render_dir = (raw_dir if raw_dir.is_absolute()
                      else path.parent / raw_dir).resolve()
        if render_dir in render_dirs:
            first_line, first_mesh = render_dirs[render_dir]
            raise ValueError(
                f"{location}: render directory is already assigned to "
                f"mesh_id {first_mesh!r} at line {first_line}: {render_dir}"
            )
        render_dirs[render_dir] = (line_number, row["mesh_id"])
        render_manifest = render_dir / "manifest.csv"
        if not render_manifest.is_file():
            raise FileNotFoundError(
                f"{location}: render manifest not found: {render_manifest}"
            )
        validate_clean_render_manifest(render_manifest)
        # A pose CSV alone is not enough provenance: it can be copied beside
        # renders from another mesh or generated under a different alignment.
        # Bind every accepted ledger row to the exact renderer contract before
        # any mask is allowed into a consensus-ready candidate.
        provenance = validate_render_sweep(
            render_dir,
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
        prior_hash = model_hash_lineages.get(provenance.model_sha256)
        if prior_hash is not None and prior_hash[0] != lineage_key:
            raise ValueError(
                f"{location}: identical model bytes claim independent mesh "
                f"lineages (first at line {prior_hash[1]})"
            )
        model_hash_lineages[provenance.model_sha256] = (
            lineage_key,
            line_number,
        )

        accepted_sets.append(RenderSet(
            renders_dir=render_dir,
            mesh_id=row["mesh_id"],
            mesh_lineage=row["mesh_lineage"],
            asset_id=row["asset_id"],
            status=row["status"],
            line_number=line_number,
            provenance=provenance,
        ))
        counts["accepted"] += 1

    independent_lineages = {
        render_set.mesh_lineage.casefold() for render_set in accepted_sets
    }
    if len(independent_lineages) < 2:
        raise ValueError(
            "consensus-ready build requires at least 2 accepted independent "
            f"non-empty mesh_lineages; found {len(independent_lineages)}"
        )
    return accepted_sets, counts


def _alias_projection(record: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "memory_id", "family", "class_id", "variant", "asset_id",
        "source_group", "split", "mesh_id", "mesh_lineage", "accepted",
        "quality", "pose_confidence", "parent_id", "aug_mode", "source",
        "mask_path", "source_file_sha256", "canonical_sha256", "yaw_deg",
        "pitch_deg", "roll_deg", "pose_source", "render_set_status",
        "renders_dir", "render_manifest_sha256", "render_config_sha256",
        "render_config_file_sha256", "model_sha256", "pose_convention",
    )
    return {field: record.get(field, "") for field in fields}


def _metadata(
    records: list[dict[str, Any]],
    aliases: list[list[dict[str, Any]]],
    build_config_sha256: str,
) -> dict[str, np.ndarray]:
    metadata = {
        field: np.asarray(
            [str(record.get(field, "")) for record in records],
            dtype=np.str_,
        )
        for field in TEXT_METADATA_FIELDS
    }
    metadata["alias_count"] = np.asarray(
        [len(group) for group in aliases], dtype=np.int32
    )
    metadata["alias_memory_ids"] = np.asarray([
        _stable_json([str(alias.get("memory_id", "")) for alias in group])
        for group in aliases
    ], dtype=np.str_)
    metadata["alias_mesh_lineages"] = np.asarray([
        _stable_json(sorted({
            str(alias.get("mesh_lineage", ""))
            for alias in group
            if alias.get("mesh_lineage", "")
        }))
        for group in aliases
    ], dtype=np.str_)
    metadata["build_config_sha256"] = np.asarray(
        [build_config_sha256] * len(records), dtype=np.str_
    )
    return metadata


def _load_mask(path: os.PathLike[str] | str) -> np.ndarray:
    with Image.open(path) as image:
        if "A" in image.getbands():
            pixels = np.asarray(image.getchannel("A"))
        else:
            pixels = np.asarray(image.convert("L"))
    return pixels > 127


def _verify_candidate(
    bank_path: Path,
    *,
    expected_features: np.ndarray,
    expected_poses: np.ndarray,
    expected_sources: np.ndarray,
    records: list[dict[str, Any]],
) -> Bank:
    loaded = Bank.load(bank_path)
    if loaded.representation != "exact_cosine":
        raise RuntimeError("candidate self-verification failed: not exact_cosine")
    if not np.array_equal(loaded.M, expected_features):
        raise RuntimeError("candidate self-verification failed: memories changed")
    if not np.array_equal(loaded.poses, expected_poses):
        raise RuntimeError("candidate self-verification failed: poses changed")
    if not np.array_equal(loaded.sources.astype(str),
                          expected_sources.astype(str)):
        raise RuntimeError("candidate self-verification failed: sources changed")
    expected_ids = [record["memory_id"] for record in records]
    if list(loaded.metadata.get("memory_id", ())) != expected_ids:
        raise RuntimeError(
            "candidate self-verification failed: memory_id metadata changed"
        )
    if "mesh_lineage" not in loaded.metadata:
        raise RuntimeError(
            "candidate self-verification failed: mesh_lineage metadata missing"
        )
    render_lineages = {
        str(lineage).casefold()
        for family, lineage in zip(
            loaded.metadata["family"], loaded.metadata["mesh_lineage"]
        )
        if str(family) == "render" and str(lineage)
    }
    if len(render_lineages) < 2:
        raise RuntimeError(
            "candidate self-verification failed: cross-lineage evidence lost"
        )

    scores = loaded.score_vector(_load_mask(records[0]["mask_path"]))
    if (scores is None or scores.shape != (len(records),)
            or not np.isfinite(scores).all()):
        raise RuntimeError(
            "candidate self-verification failed: public scoring path invalid"
        )
    return loaded


def _temp_path(final_path: Path) -> Path:
    token = uuid.uuid4().hex
    return final_path.with_name(
        f".{final_path.stem}.{token}.tmp{final_path.suffix}"
    )


def _validate_outputs(
    bank_path: Path,
    sidecar_path: Path,
    report_path: Path,
    *,
    overwrite: bool,
    protected_inputs: Iterable[Path] = (),
) -> None:
    outputs = (bank_path, sidecar_path, report_path)
    if len(set(outputs)) != len(outputs):
        raise ValueError("bank, sidecar, and report outputs must be different")
    assert_safe_output_paths(
        outputs,
        role="multi-geometry candidate output",
        protected_artifacts=protected_inputs,
    )
    if bank_path.suffix.lower() != ".npz":
        raise ValueError("candidate bank output must end in .npz")
    if sidecar_path.suffix.lower() != ".csv":
        raise ValueError("candidate sidecar output must end in .csv")
    if report_path.suffix.lower() != ".json":
        raise ValueError("candidate build report output must end in .json")
    if not overwrite:
        existing = [str(path) for path in outputs if path.exists()]
        if existing:
            raise FileExistsError(
                "refusing to overwrite candidate outputs: " + ", ".join(existing)
            )


def _write_sidecar(
    path: Path,
    *,
    records: list[dict[str, Any]],
    aliases: list[list[dict[str, Any]]],
    bank_path: Path,
    bank_sha256: str,
    gamma: float,
    build_config_sha256: str,
    render_set_manifest_path: Path,
    render_set_manifest_sha256: str,
    asset_registry_path: Path,
    asset_registry_sha256: str,
    source_manifest_path: str,
    source_manifest_sha256: str,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=SIDECAR_FIELDS, extrasaction="ignore"
        )
        writer.writeheader()
        for index, (record, alias_group) in enumerate(zip(records, aliases)):
            projected_aliases = [
                _alias_projection(alias) for alias in alias_group
            ]
            row = dict(record)
            row.update({
                "index": index,
                "alias_count": len(projected_aliases),
                "alias_memory_ids": _stable_json([
                    alias["memory_id"] for alias in projected_aliases
                ]),
                "alias_mesh_lineages": _stable_json(sorted({
                    str(alias["mesh_lineage"])
                    for alias in projected_aliases
                    if alias["mesh_lineage"]
                })),
                "aliases_json": _stable_json(projected_aliases),
                "schema_version": SCHEMA_VERSION,
                "target_class_id": TARGET_CLASS_ID,
                "representation": "exact_cosine",
                "gamma": gamma,
                "canon": CANON,
                "clean": "true",
                "include_aug": "false",
                "bank_path": str(bank_path),
                "bank_sha256": bank_sha256,
                "build_config_sha256": build_config_sha256,
                "render_set_manifest_path": str(render_set_manifest_path),
                "render_set_manifest_sha256": render_set_manifest_sha256,
                "asset_registry_path": str(asset_registry_path),
                "asset_registry_sha256": asset_registry_sha256,
                "source_manifest_path": source_manifest_path,
                "source_manifest_sha256": source_manifest_sha256,
            })
            writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def _write_report(path: Path, report: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write(_stable_json(report, indent=2))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _family_counts(records: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        family = str(record.get("family", ""))
        counts[family] = counts.get(family, 0) + 1
    return dict(sorted(counts.items()))


def build_candidate(
    render_set_manifest: os.PathLike[str] | str,
    *,
    out: os.PathLike[str] | str,
    sidecar_out: os.PathLike[str] | str,
    report_out: os.PathLike[str] | str,
    source_manifest: os.PathLike[str] | str | None = None,
    asset_registry: os.PathLike[str] | str | None = None,
    gamma: float = GAMMA,
    overwrite: bool = False,
) -> tuple[Path, Path, Path]:
    """Build and atomically publish one consensus-ready candidate artifact."""

    gamma = float(gamma)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be a finite positive number")

    bank_path = Path(out).expanduser().resolve()
    sidecar_path = Path(sidecar_out).expanduser().resolve()
    report_path = Path(report_out).expanduser().resolve()
    set_manifest_path = Path(render_set_manifest).expanduser().resolve()
    asset_registry_path = (
        Path(asset_registry).expanduser().resolve()
        if asset_registry is not None
        else set_manifest_path.parent / "assets.csv"
    )
    source_path = (
        Path(source_manifest).expanduser().resolve()
        if source_manifest is not None else None
    )
    input_paths = {set_manifest_path, asset_registry_path}
    if source_path is not None:
        input_paths.add(source_path)
    _validate_outputs(
        bank_path,
        sidecar_path,
        report_path,
        overwrite=overwrite,
        protected_inputs=input_paths,
    )
    colliding_inputs = input_paths & {bank_path, sidecar_path, report_path}
    if colliding_inputs:
        raise ValueError(
            "output path collides with an input manifest: "
            + ", ".join(str(path) for path in sorted(colliding_inputs))
        )

    render_sets, render_set_counts = load_render_set_manifest(
        set_manifest_path,
        asset_registry=asset_registry_path,
    )
    input_paths.update(render_set.renders_dir for render_set in render_sets)
    _validate_outputs(
        bank_path,
        sidecar_path,
        report_path,
        overwrite=overwrite,
        protected_inputs=input_paths,
    )
    set_manifest_sha256 = _sha256_file(set_manifest_path)
    asset_registry_sha256 = _sha256_file(asset_registry_path)

    features: list[np.ndarray] = []
    poses: list[tuple[float, float, float]] = []
    records: list[dict[str, Any]] = []
    aliases: list[list[dict[str, Any]]] = []
    all_render_features: list[np.ndarray] = []
    all_render_poses: list[tuple[float, float, float]] = []
    render_reports: list[dict[str, Any]] = []

    for render_set in render_sets:
        render_manifest = render_set.renders_dir / "manifest.csv"
        render_manifest_hash = render_set.provenance.manifest_sha256
        loaded_features, loaded_poses, _masks, loaded_records = load_renders(
            render_set.renders_dir, mesh_id=render_set.mesh_id
        )
        for record in loaded_records:
            record.update({
                "asset_id": render_set.asset_id,
                "mesh_lineage": render_set.mesh_lineage,
                "render_set_status": render_set.status,
                "renders_dir": str(render_set.renders_dir),
                "render_manifest_sha256": render_manifest_hash,
                "render_config_sha256": (
                    render_set.provenance.config_sha256
                ),
                "render_config_file_sha256": (
                    render_set.provenance.config_file_sha256
                ),
                "model_sha256": render_set.provenance.model_sha256,
                "pose_convention": render_set.provenance.pose_convention,
            })

        matrix = np.stack(loaded_features).astype(np.float32)
        kept, mesh_aliases = dedupe_with_aliases(matrix, loaded_records)
        for retained_index, mesh_alias_group in zip(kept, mesh_aliases):
            features.append(loaded_features[retained_index])
            poses.append(loaded_poses[retained_index])
            records.append(loaded_records[retained_index])
            aliases.append(mesh_alias_group)
            all_render_features.append(loaded_features[retained_index])
            all_render_poses.append(loaded_poses[retained_index])

        render_reports.append({
            "asset_id": render_set.asset_id,
            "line_number": render_set.line_number,
            "mesh_id": render_set.mesh_id,
            "mesh_lineage": render_set.mesh_lineage,
            "render_manifest_path": str(render_manifest),
            "render_manifest_sha256": render_manifest_hash,
            "render_config_path": str(render_set.provenance.config_path),
            "render_config_sha256": render_set.provenance.config_sha256,
            "render_config_file_sha256": (
                render_set.provenance.config_file_sha256
            ),
            "model_sha256": render_set.provenance.model_sha256,
            "pose_convention": render_set.provenance.pose_convention,
            "alignment_deg": list(render_set.provenance.alignment_deg),
            "grid_steps": list(render_set.provenance.grid_steps),
            "resolution": render_set.provenance.resolution,
            "blender_version": render_set.provenance.blender_version,
            "renders_dir": str(render_set.renders_dir),
            "status": render_set.status,
            "loaded_memories": len(loaded_features),
            "retained_memories": len(kept),
            "deduped_within_mesh": len(loaded_features) - len(kept),
        })

    source_manifest_path = ""
    source_manifest_sha256 = ""
    source_counts = {
        "rows": 0, "included": 0, "rejected": 0,
        "wrong_class": 0, "non_bank_split": 0,
    }
    if source_path is not None:
        if not source_path.is_file():
            raise FileNotFoundError(f"source manifest not found: {source_path}")
        source_manifest_path = str(source_path)
        source_manifest_sha256 = _sha256_file(source_path)
        source_features, source_records, source_counts = load_source_manifest(
            source_path,
            asset_registry=asset_registry_path,
        )
        for record in source_records:
            if (str(record.get("family", "")) == "render_aug"
                    or str(record.get("aug_mode", "")).strip()):
                raise ValueError(
                    "multi-geometry candidate forbids degraded/augmented "
                    f"source memory {record.get('memory_id', '')!r}"
                )
            record.update({
                "mesh_lineage": "",
                "render_set_status": "",
                "renders_dir": "",
                "render_manifest_sha256": "",
                "render_config_sha256": "",
                "render_config_file_sha256": "",
                "model_sha256": "",
                "pose_convention": "",
            })
        source_poses = assign_source_poses(
            source_features,
            source_records,
            all_render_features,
            all_render_poses,
        )
        features.extend(source_features)
        poses.extend(source_poses)
        records.extend(source_records)
        aliases.extend([[] for _ in source_records])

    validate_unique_memory_ids(records)
    if any(record.get("family") == "render_aug" for record in records):
        raise RuntimeError("internal error: degraded render entered clean bank")

    feature_matrix = np.stack(features).astype(np.float32)
    poses_array = np.asarray(poses, dtype=np.float32)
    sources = np.asarray(
        [str(record.get("source", record.get("family", "")))
         for record in records],
        dtype=np.str_,
    )
    independent_lineages = sorted(
        {render_set.mesh_lineage for render_set in render_sets},
        key=str.casefold,
    )
    build_config = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "shahed136_multi_geometry_candidate",
        "target_class_id": TARGET_CLASS_ID,
        "representation": "exact_cosine",
        "gamma": gamma,
        "canon": CANON,
        "clean": True,
        "include_aug": False,
        "dedupe_strategy": "within-mesh-only-v1",
        "dedupe_threshold": 0.9999,
        "dedupe_report_threshold": 0.995,
        "render_set_manifest_path": str(set_manifest_path),
        "render_set_manifest_sha256": set_manifest_sha256,
        "asset_registry_path": str(asset_registry_path),
        "asset_registry_sha256": asset_registry_sha256,
        "source_manifest_path": source_manifest_path,
        "source_manifest_sha256": source_manifest_sha256,
        "independent_mesh_lineages": independent_lineages,
        "render_sets": render_reports,
        "retained_memories": len(feature_matrix),
    }
    build_config_sha256 = _sha256_json(build_config)
    metadata = _metadata(records, aliases, build_config_sha256)
    bank = Bank(
        feature_matrix,
        poses_array,
        encoder=None,
        sources=sources,
        representation="exact_cosine",
        gamma=gamma,
        metadata=metadata,
    )

    for path in (bank_path, sidecar_path, report_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    temp_bank = _temp_path(bank_path)
    temp_sidecar = _temp_path(sidecar_path)
    temp_report = _temp_path(report_path)
    try:
        bank.save(temp_bank)
        _verify_candidate(
            temp_bank,
            expected_features=feature_matrix,
            expected_poses=poses_array,
            expected_sources=sources,
            records=records,
        )
        bank_sha256 = _sha256_file(temp_bank)
        _write_sidecar(
            temp_sidecar,
            records=records,
            aliases=aliases,
            bank_path=bank_path,
            bank_sha256=bank_sha256,
            gamma=gamma,
            build_config_sha256=build_config_sha256,
            render_set_manifest_path=set_manifest_path,
            render_set_manifest_sha256=set_manifest_sha256,
            asset_registry_path=asset_registry_path,
            asset_registry_sha256=asset_registry_sha256,
            source_manifest_path=source_manifest_path,
            source_manifest_sha256=source_manifest_sha256,
        )
        sidecar_sha256 = _sha256_file(temp_sidecar)
        report = {
            "schema_version": SCHEMA_VERSION,
            "artifact_type": "shahed136_multi_geometry_candidate_build",
            "target_class_id": TARGET_CLASS_ID,
            "consensus_ready": True,
            "independent_mesh_lineages": independent_lineages,
            "build_config": build_config,
            "build_config_sha256": build_config_sha256,
            "inputs": {
                "render_set_manifest": {
                    "path": str(set_manifest_path),
                    "sha256": set_manifest_sha256,
                    "counts": render_set_counts,
                },
                "asset_registry": {
                    "path": str(asset_registry_path),
                    "sha256": asset_registry_sha256,
                },
                "source_manifest": {
                    "path": source_manifest_path,
                    "sha256": source_manifest_sha256,
                    "counts": source_counts,
                },
            },
            "memory_counts": {
                "total": len(records),
                "render": sum(
                    record.get("family") == "render" for record in records
                ),
                "reviewed_source": sum(
                    record.get("family") in {"real", "drawing"}
                    for record in records
                ),
                "by_family": _family_counts(records),
                "by_mesh_lineage": {
                    lineage: sum(
                        record.get("mesh_lineage") == lineage
                        for record in records
                    )
                    for lineage in independent_lineages
                },
            },
            "outputs": {
                "bank": {"path": str(bank_path), "sha256": bank_sha256},
                "sidecar": {
                    "path": str(sidecar_path),
                    "sha256": sidecar_sha256,
                },
                "report": {"path": str(report_path)},
            },
            "self_verification": {
                "status": "passed",
                "representation": "exact_cosine",
                "scoring_path_exercised": True,
                "cross_lineage_metadata_verified": True,
            },
        }
        _write_report(temp_report, report)

        # Re-check immediately before publication.  os.replace gives atomic
        # readers a complete artifact; the initial no-overwrite check protects
        # existing candidate outputs in normal single-builder operation.
        _validate_outputs(
            bank_path,
            sidecar_path,
            report_path,
            overwrite=overwrite,
            protected_inputs=input_paths,
        )
        os.replace(temp_bank, bank_path)
        os.replace(temp_sidecar, sidecar_path)
        os.replace(temp_report, report_path)
    finally:
        for temporary in (temp_bank, temp_sidecar, temp_report):
            temporary.unlink(missing_ok=True)

    return bank_path, sidecar_path, report_path


__all__ = [
    "INVALID_LINEAGES",
    "RENDER_SET_FIELDS",
    "RenderSet",
    "SCHEMA_VERSION",
    "SIDECAR_FIELDS",
    "build_candidate",
    "load_render_set_manifest",
]
