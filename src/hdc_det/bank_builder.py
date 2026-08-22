"""Reusable construction logic for silhouette memory banks.

The default invocation preserves the v2 bank behavior (renders, degraded
renders, and optional ``--reals`` directories encoded with RFF).  ``--clean``
builds the leakage-auditable Shahed-136 baseline: clean renders plus only
reviewed, accepted source-manifest rows, with no degraded bank exemplars.

Examples::

    uv run python tools/build_bank.py --no-aug --reals harvest/photos
    uv run python tools/build_bank.py --clean --representation exact_cosine \
        --mesh-id shahed136_mesh_a --source-manifest clean_sources.csv \
        --manifest-out data/bank_clean.manifest.csv \
        --out data/bank_clean.npz
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageFilter

from hdc_det import paths
from hdc_det.asset_registry import (
    load_positive_source_index,
    validate_positive_source_binding,
)
from hdc_det.hdc import Bank, CANON, GAMMA, RFFEncoder, normalize_mask
from hdc_det.output_safety import assert_safe_output_paths
from hdc_det.positive_validation import validate_positive_markers


# Stratified augmentation subset: every 2nd yaw, every 2nd roll, all pitches.
AUG_YAW_STEP = 30.0
AUG_ROLL_STEP = 60.0
AUG_MODES = ("blur", "px15")

TARGET_CLASS_ID = "shahed_136"
SOURCE_BINDING_FIELDS = (
    "evidence_run_path",
    "evidence_run_sha256",
    "evidence_manifest_path",
    "evidence_manifest_sha256",
    "evidence_record_id",
    "evidence_mask_sha256",
    "evidence_review_status",
)
SOURCE_MANIFEST_FIELDS = (
    "mask_path",
    "memory_id",
    "family",
    "class_id",
    "variant",
    "asset_id",
    "source_group",
    "split",
    "mesh_id",
    "accepted",
    "quality",
    "pose_confidence",
    "parent_id",
    "aug_mode",
    "intended_use",
    "bank_inclusion_authorized",
    *SOURCE_BINDING_FIELDS,
)
INCLUDED_REQUIRED_FIELDS = (
    "mask_path",
    "memory_id",
    "family",
    "class_id",
    "variant",
    "asset_id",
    "source_group",
    "split",
    "quality",
    "pose_confidence",
)
POSE_FIELDS = ("yaw_deg", "pitch_deg", "roll_deg")
BANK_SPLITS = frozenset(("bank", "train"))
SOURCE_FAMILIES = frozenset(("real", "drawing"))
ABLATION_INTENDED_USE = "offline_descriptor_ablation_only"
ABLATION_RUN_PURPOSES = frozenset(
    {
        "review_only_positive_segmentation_staging",
        "reviewed_technical_drawing_ablation_bundle",
    }
)
ABLATION_REVIEW_STATUSES = frozenset(
    {
        "accepted_offline_ablation",
        "staging_pass_display_only",
    }
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

OUTPUT_FIELDS = (
    "index",
    "memory_id",
    "family",
    "class_id",
    "variant",
    "asset_id",
    "source_group",
    "split",
    "mesh_id",
    "accepted",
    "quality",
    "pose_confidence",
    "parent_id",
    "aug_mode",
    "intended_use",
    "bank_inclusion_authorized",
    *SOURCE_BINDING_FIELDS,
    "source",
    "mask_path",
    "source_file_sha256",
    "canonical_sha256",
    "yaw_deg",
    "pitch_deg",
    "roll_deg",
    "pose_source",
    "schema_version",
    "representation",
    "gamma",
    "canon",
    "clean",
    "include_aug",
    "rff_dim",
    "rff_seed",
    "renders_dir",
    "render_manifest_sha256",
    "retained_memory_count",
    "memory_dim",
    "bank_path",
    "bank_sha256",
    "build_config_sha256",
    "source_manifest_path",
    "source_manifest_sha256",
    "alias_count",
    "alias_memory_ids",
    "aliases_json",
)


def _sha256_file(path: os.PathLike[str] | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(feature: np.ndarray) -> str:
    canonical = np.asarray(feature, dtype="<f4")
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def _config_sha256(config: dict[str, Any]) -> str:
    return hashlib.sha256(_stable_json(config).encode("utf-8")).hexdigest()


def _canonical_class_id(value: str) -> str:
    return "_".join(part for part in "".join(
        c.lower() if c.isalnum() else " " for c in value.strip()
    ).split() if part)


def _parse_bool(value: str, *, location: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise ValueError(
        f"{location}: accepted must be an explicit true/false value, "
        f"got {value!r}")


def _mask_from_path(path: os.PathLike[str] | str) -> np.ndarray:
    with Image.open(path) as image:
        if "A" in image.getbands():
            pixels = np.asarray(image.getchannel("A"))
        else:
            pixels = np.asarray(image.convert("L"))
    return pixels > 127


def _normalized_feature(path: os.PathLike[str] | str) -> tuple[np.ndarray,
                                                                np.ndarray]:
    mask = _mask_from_path(path)
    feature = normalize_mask(mask)
    if feature is None:
        raise ValueError(f"empty silhouette mask: {path}")
    return np.asarray(feature, dtype=np.float32), mask


def _source_label(record: dict[str, Any]) -> str:
    family = str(record["family"])
    group = str(record.get("source_group", ""))
    if family in {"render", "render_aug"}:
        return family
    return f"{family}:{group}" if group else family


def degrade(mask: np.ndarray, mode: str) -> np.ndarray:
    """Degrade a binary mask the way field conditions would (calibrate.py)."""
    image = Image.fromarray(mask.astype(np.uint8) * np.uint8(255))
    if mode == "erode":
        image = image.filter(ImageFilter.MinFilter(9))
    elif mode == "blur":
        image = image.filter(ImageFilter.GaussianBlur(6))
    elif mode.startswith("px"):
        n = int(mode[2:])
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            return mask
        crop = image.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        scale = n / max(crop.size)
        small = crop.resize(
            (max(1, round(crop.size[0] * scale)),
             max(1, round(crop.size[1] * scale))),
            Image.BILINEAR,
        )
        image = small.resize(crop.size, Image.BILINEAR)
    else:
        raise ValueError(f"unknown degradation mode: {mode}")
    return np.asarray(image, dtype=np.uint8) > 127


def load_renders(
    renders_dir: os.PathLike[str] | str | None = None,
    *,
    mesh_id: str = "legacy_mesh",
) -> tuple[list[np.ndarray], list[tuple[float, float, float]],
           list[tuple[np.ndarray, tuple[float, float, float], dict[str, Any]]],
           list[dict[str, Any]]]:
    """Load render masks, canonical features, poses, and rich provenance."""
    root = Path(paths.RENDERS_DIR if renders_dir is None else renders_dir)
    manifest_path = root / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"render manifest not found: {manifest_path}")
    if not mesh_id.strip():
        raise ValueError("--mesh-id must be non-empty")

    with manifest_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"filename", "yaw_deg", "pitch_deg", "roll_deg"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"{manifest_path}: missing render columns: "
                f"{', '.join(sorted(missing))}")
        rows = list(reader)

    feats: list[np.ndarray] = []
    poses: list[tuple[float, float, float]] = []
    masks: list[tuple[np.ndarray, tuple[float, float, float],
                      dict[str, Any]]] = []
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for i, row in enumerate(rows, start=2):
        filename = row["filename"].strip()
        if not filename:
            raise ValueError(f"{manifest_path}:{i}: empty filename")
        source_path = (root / filename).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(
                f"{manifest_path}:{i}: render file not found: {source_path}")
        try:
            pose = tuple(float(row[field]) for field in POSE_FIELDS)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{manifest_path}:{i}: invalid yaw/pitch/roll") from exc
        if not np.isfinite(pose).all():
            raise ValueError(f"{manifest_path}:{i}: pose must be finite")

        feature, mask = _normalized_feature(source_path)
        memory_id = f"render:{mesh_id}:{Path(filename).stem}"
        if memory_id in seen_ids:
            raise ValueError(f"duplicate render memory_id: {memory_id}")
        seen_ids.add(memory_id)
        record = {
            "memory_id": memory_id,
            "family": "render",
            "class_id": TARGET_CLASS_ID,
            "variant": "shahed_136",
            "asset_id": mesh_id,
            "source_group": f"render:{mesh_id}",
            "split": "bank",
            "mesh_id": mesh_id,
            "accepted": "true",
            "quality": "clean_render",
            "pose_confidence": "known",
            "parent_id": "",
            "aug_mode": "",
            "source": "render",
            "mask_path": str(source_path),
            "source_file_sha256": _sha256_file(source_path),
            "canonical_sha256": _canonical_sha256(feature),
            "yaw_deg": pose[0],
            "pitch_deg": pose[1],
            "roll_deg": pose[2],
            "pose_source": "render_manifest",
        }
        feats.append(feature)
        poses.append(pose)
        masks.append((mask, pose, record))
        records.append(record)
        if i % 500 == 1:
            print(f"  renders {i - 1}/{len(rows)}")

    if not feats:
        raise ValueError(f"{manifest_path}: no render memories")
    return feats, poses, masks, records


def aug_features(
    render_masks: Iterable[
        tuple[np.ndarray, tuple[float, float, float], dict[str, Any]]
    ],
) -> tuple[list[np.ndarray], list[tuple[float, float, float]],
           list[dict[str, Any]]]:
    feats: list[np.ndarray] = []
    poses: list[tuple[float, float, float]] = []
    records: list[dict[str, Any]] = []
    for alpha, pose, parent in render_masks:
        yaw, _pitch, roll = pose
        if yaw % AUG_YAW_STEP or roll % AUG_ROLL_STEP:
            continue
        for mode in AUG_MODES:
            feature = normalize_mask(degrade(alpha, mode))
            if feature is None:
                continue
            feature = np.asarray(feature, dtype=np.float32)
            memory_id = f"{parent['memory_id']}:{mode}"
            record = dict(parent)
            record.update({
                "memory_id": memory_id,
                "family": "render_aug",
                "source_group": parent["source_group"],
                "quality": "degraded_render",
                "pose_confidence": "known",
                "parent_id": parent["memory_id"],
                "aug_mode": mode,
                "source": "render_aug",
                "canonical_sha256": _canonical_sha256(feature),
                "pose_source": "parent_render",
            })
            feats.append(feature)
            poses.append(pose)
            records.append(record)
    return feats, poses, records


def load_reals(
    harvest_dirs: Iterable[os.PathLike[str] | str],
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Load legacy real directories while preserving the original CLI.

    These inputs are intentionally rejected by ``--clean`` because they do
    not carry enough provenance to enforce acceptance and split discipline.
    """
    feats: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for raw_dir in harvest_dirs:
        directory = Path(raw_dir)
        sil_dir = directory / "sil" if (directory / "sil").is_dir() else directory
        accept_path = directory / "accept.txt"
        if accept_path.exists():
            names = [
                line.strip()
                for line in accept_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
        else:
            names = sorted(path.name for path in sil_dir.iterdir()
                           if path.suffix.lower() == ".png")
        for name in names:
            source_path = (sil_dir / name).resolve()
            if not source_path.is_file():
                raise FileNotFoundError(
                    f"accepted legacy silhouette not found: {source_path}")
            feature, _ = _normalized_feature(source_path)
            origin = (name.split("__", 1)[0] if "__" in name
                      else directory.resolve().name)
            base_id = f"legacy-real:{origin}:{source_path.stem}"
            memory_id = base_id
            suffix = 2
            while memory_id in seen_ids:
                memory_id = f"{base_id}:{suffix}"
                suffix += 1
            seen_ids.add(memory_id)
            feats.append(feature)
            records.append({
                "memory_id": memory_id,
                "family": "real",
                "class_id": TARGET_CLASS_ID,
                "variant": "legacy_unreviewed",
                "asset_id": source_path.stem,
                "source_group": origin,
                "split": "legacy_unspecified",
                "mesh_id": "",
                "accepted": "legacy_implicit",
                "quality": "legacy_unreviewed",
                "pose_confidence": "estimated",
                "parent_id": "",
                "aug_mode": "",
                "source": f"real:{origin}",
                "mask_path": str(source_path),
                "source_file_sha256": _sha256_file(source_path),
                "canonical_sha256": _canonical_sha256(feature),
                "yaw_deg": "",
                "pitch_deg": "",
                "roll_deg": "",
                "pose_source": "exact_render_cosine",
            })
    return feats, records


def _validate_source_headers(path: Path, fieldnames: list[str] | None) -> None:
    fields = list(fieldnames or ())
    if len(fields) != len(set(fields)):
        raise ValueError(f"{path}: source manifest has duplicate columns")
    missing = set(SOURCE_MANIFEST_FIELDS) - set(fields)
    if missing:
        raise ValueError(
            f"{path}: missing required source-manifest columns: "
            f"{', '.join(sorted(missing))}")
    present_pose = set(POSE_FIELDS) & set(fields)
    if present_pose and present_pose != set(POSE_FIELDS):
        raise ValueError(
            f"{path}: pose columns must include all of "
            f"{', '.join(POSE_FIELDS)} or none")


def _resolve_source_relative_path(
    value: str,
    *,
    manifest_root: Path,
    field: str,
    location: str,
) -> Path:
    """Resolve a portable path confined below the source-manifest root."""

    if not value:
        raise ValueError(f"{location}: {field} is required")
    if "\\" in value:
        raise ValueError(f"{location}: {field} must use '/' separators")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(
            f"{location}: {field} must be a confined relative path"
        )
    root = manifest_root.resolve()
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"{location}: {field} escapes the source-manifest root"
        ) from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"{location}: {field} not found: {resolved}")
    return resolved


def _require_declared_sha256(
    value: str,
    path: Path,
    *,
    field: str,
    location: str,
) -> str:
    if _SHA256.fullmatch(value) is None:
        raise ValueError(f"{location}: {field} must be lowercase SHA-256")
    actual = _sha256_file(path)
    if actual != value:
        raise ValueError(
            f"{location}: {field} mismatch for {path}: "
            f"declared={value}, actual={actual}"
        )
    return actual


def _json_object_without_duplicate_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"evidence run.json repeats key {key!r}")
        result[key] = value
    return result


def _validate_ablation_evidence_binding(
    row: dict[str, str],
    *,
    source_manifest: Path,
    source_path: Path,
    location: str,
) -> None:
    """Verify an ablation mask against its immutable reviewed evidence bundle.

    The source row alone is not an authority.  It must bind the exact bytes of
    the evidence run, its reviewed manifest row, and the selected mask.  A SAM
    staging output can be such a bundle, but the schema also supports reviewed
    deterministic drawing extractions without pretending they came from SAM.
    The run and manifest must independently forbid production bank use.
    """

    missing = [field for field in SOURCE_BINDING_FIELDS if not row.get(field)]
    if missing:
        raise ValueError(
            f"{location}: ablation source is missing evidence binding values: "
            f"{', '.join(missing)}"
        )

    root = source_manifest.parent
    run_path = _resolve_source_relative_path(
        row["evidence_run_path"],
        manifest_root=root,
        field="evidence_run_path",
        location=location,
    )
    evidence_manifest = _resolve_source_relative_path(
        row["evidence_manifest_path"],
        manifest_root=root,
        field="evidence_manifest_path",
        location=location,
    )
    if run_path.name != "run.json" or evidence_manifest.name != "manifest.csv":
        raise ValueError(
            f"{location}: evidence binding must name run.json and manifest.csv"
        )
    if run_path.parent != evidence_manifest.parent:
        raise ValueError(
            f"{location}: evidence run and manifest must share one directory"
        )
    _require_declared_sha256(
        row["evidence_run_sha256"],
        run_path,
        field="evidence_run_sha256",
        location=location,
    )
    manifest_sha256 = _require_declared_sha256(
        row["evidence_manifest_sha256"],
        evidence_manifest,
        field="evidence_manifest_sha256",
        location=location,
    )

    try:
        run = json.loads(
            run_path.read_text(encoding="utf-8"),
            object_pairs_hook=_json_object_without_duplicate_keys,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{location}: invalid evidence run.json") from exc
    if not isinstance(run, dict):
        raise ValueError(f"{location}: evidence run.json must be an object")
    if run.get("bank_inclusion_authorized") is not False:
        raise ValueError(
            f"{location}: evidence run must explicitly forbid bank inclusion"
        )
    if run.get("source_integrity_verified") is not True:
        raise ValueError(
            f"{location}: evidence run did not verify source integrity"
        )
    if run.get("purpose") not in ABLATION_RUN_PURPOSES:
        raise ValueError(
            f"{location}: unsupported ablation evidence purpose "
            f"{run.get('purpose')!r}"
        )
    if run.get("manifest_sha256") != manifest_sha256:
        raise ValueError(
            f"{location}: run.json does not bind the evidence manifest bytes"
        )

    with evidence_manifest.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        evidence_fields = list(reader.fieldnames or ())
        if len(evidence_fields) != len(set(evidence_fields)):
            raise ValueError(
                f"{location}: evidence manifest has duplicate columns"
            )
        required = {
            "segmentation_id",
            "asset_id",
            "source_group",
            "mask_path",
            "mask_sha256",
            "review_status",
            "bank_inclusion_authorized",
        }
        missing_headers = required - set(evidence_fields)
        if missing_headers:
            raise ValueError(
                f"{location}: evidence manifest is missing columns: "
                f"{', '.join(sorted(missing_headers))}"
            )
        matches = [
            {key: (value or "").strip() for key, value in candidate.items()}
            for candidate in reader
            if (candidate.get("segmentation_id") or "").strip()
            == row["evidence_record_id"]
        ]
    if len(matches) != 1:
        raise ValueError(
            f"{location}: evidence_record_id must match exactly one reviewed row"
        )
    staged = matches[0]
    if staged["bank_inclusion_authorized"] != "false":
        raise ValueError(
            f"{location}: evidence row must explicitly forbid bank inclusion"
        )
    review_status = row["evidence_review_status"]
    if review_status not in ABLATION_REVIEW_STATUSES:
        raise ValueError(
            f"{location}: evidence_review_status {review_status!r} is not an "
            "accepted ablation review state"
        )
    if staged["review_status"] != review_status:
        raise ValueError(
            f"{location}: source and evidence review statuses do not match"
        )
    for field in ("asset_id", "source_group"):
        if staged[field] != row[field]:
            raise ValueError(
                f"{location}: evidence {field} does not match source row"
            )
    if row["parent_id"] != row["evidence_record_id"]:
        raise ValueError(
            f"{location}: parent_id must equal evidence_record_id"
        )

    staged_mask = _resolve_source_relative_path(
        staged["mask_path"],
        manifest_root=evidence_manifest.parent,
        field="evidence mask_path",
        location=location,
    )
    if staged_mask != source_path:
        raise ValueError(
            f"{location}: source mask_path does not match the evidence mask"
        )
    mask_sha256 = row["evidence_mask_sha256"]
    if staged["mask_sha256"] != mask_sha256:
        raise ValueError(
            f"{location}: source and evidence mask SHA-256 values do not match"
        )
    _require_declared_sha256(
        mask_sha256,
        staged_mask,
        field="evidence_mask_sha256",
        location=location,
    )


def load_source_manifest(
    manifest_path: os.PathLike[str] | str,
    *,
    asset_registry: os.PathLike[str] | str | None = None,
    allow_ablation_only: bool = False,
) -> tuple[list[np.ndarray], list[dict[str, Any]], dict[str, int]]:
    """Load reviewed Shahed-136 source rows under fail-closed rules.

    Only explicitly accepted Shahed-136 rows assigned to ``bank`` or ``train``
    enter the build.  Wrong-class, rejected, and evaluation/test rows remain in
    the review ledger but are excluded from the bank.
    """
    path = Path(manifest_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"source manifest not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        _validate_source_headers(path, reader.fieldnames)
        rows = list(reader)

    positive_sources = None
    if asset_registry is not None:
        _registry_path, positive_sources = load_positive_source_index(
            asset_registry
        )

    feats: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    counts = {"rows": len(rows), "included": 0, "rejected": 0,
              "wrong_class": 0, "non_bank_split": 0}
    seen_ids: set[str] = set()
    has_pose_columns = set(POSE_FIELDS).issubset(reader.fieldnames or ())
    for line_number, raw in enumerate(rows, start=2):
        location = f"{path}:{line_number}"
        row = {key: (value or "").strip() for key, value in raw.items()}
        accepted = _parse_bool(row["accepted"], location=location)
        class_id = _canonical_class_id(row["class_id"])
        if not accepted:
            counts["rejected"] += 1
            continue
        if class_id != TARGET_CLASS_ID:
            counts["wrong_class"] += 1
            continue
        if row["split"].lower() not in BANK_SPLITS:
            counts["non_bank_split"] += 1
            continue

        authorization = row["bank_inclusion_authorized"]
        if authorization == "true":
            if row["intended_use"] == ABLATION_INTENDED_USE:
                raise ValueError(
                    f"{location}: deployable source cannot claim ablation-only use"
                )
            populated_bindings = [
                field for field in SOURCE_BINDING_FIELDS if row[field]
            ]
            if populated_bindings:
                raise ValueError(
                    f"{location}: deployable source must not carry ablation "
                    f"evidence bindings: {', '.join(populated_bindings)}"
                )
            is_ablation = False
        elif authorization == "false":
            if not allow_ablation_only:
                raise ValueError(
                    f"{location}: source explicitly forbids bank inclusion"
                )
            if row["intended_use"] != ABLATION_INTENDED_USE:
                raise ValueError(
                    f"{location}: ablation source intended_use must be exactly "
                    f"{ABLATION_INTENDED_USE!r}"
                )
            is_ablation = True
        else:
            raise ValueError(
                f"{location}: deployable source requires explicit "
                "bank_inclusion_authorized=true; ablation requires exact false"
            )

        validate_positive_markers(
            row,
            location=location,
            allowed_families=SOURCE_FAMILIES,
        )

        missing_values = [field for field in INCLUDED_REQUIRED_FIELDS
                          if not row[field]]
        if missing_values:
            raise ValueError(
                f"{location}: accepted bank row is missing provenance values: "
                f"{', '.join(missing_values)}")
        family = row["family"].lower()
        if family not in SOURCE_FAMILIES:
            raise ValueError(
                f"{location}: clean source family must be real or drawing, "
                f"got {row['family']!r}")
        if positive_sources is not None:
            validate_positive_source_binding(
                positive_sources,
                asset_id=row["asset_id"],
                family=family,
                source_group=row["source_group"],
                location=location,
            )
        memory_id = row["memory_id"]
        if memory_id in seen_ids:
            raise ValueError(f"{location}: duplicate memory_id {memory_id!r}")
        seen_ids.add(memory_id)

        raw_mask_path = Path(row["mask_path"]).expanduser()
        source_path = (raw_mask_path if raw_mask_path.is_absolute()
                       else path.parent / raw_mask_path).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(
                f"{location}: accepted mask not found: {source_path}")
        if is_ablation:
            _validate_ablation_evidence_binding(
                row,
                source_manifest=path,
                source_path=source_path,
                location=location,
            )
        feature, _ = _normalized_feature(source_path)

        pose: tuple[float, float, float] | None = None
        if has_pose_columns:
            pose_values = [row[field] for field in POSE_FIELDS]
            if any(pose_values) and not all(pose_values):
                raise ValueError(
                    f"{location}: pose values must provide all yaw/pitch/roll "
                    "or leave all three empty")
            if all(pose_values):
                try:
                    pose = tuple(float(value) for value in pose_values)
                except ValueError as exc:
                    raise ValueError(f"{location}: invalid pose values") from exc
                if not np.isfinite(pose).all():
                    raise ValueError(f"{location}: pose must be finite")

        record: dict[str, Any] = {
            key: row[key] for key in SOURCE_MANIFEST_FIELDS
        }
        record.update({
            "family": family,
            "class_id": TARGET_CLASS_ID,
            "split": row["split"].lower(),
            "accepted": "true",
            "source": f"{family}:{row['source_group']}",
            "mask_path": str(source_path),
            "source_file_sha256": _sha256_file(source_path),
            "canonical_sha256": _canonical_sha256(feature),
            "yaw_deg": "" if pose is None else pose[0],
            "pitch_deg": "" if pose is None else pose[1],
            "roll_deg": "" if pose is None else pose[2],
            "pose_source": ("source_manifest" if pose is not None
                            else "exact_render_cosine"),
        })
        feats.append(feature)
        records.append(record)
        counts["included"] += 1
    return feats, records, counts


def _pose_from_record(record: dict[str, Any]) -> tuple[float, float, float] | None:
    values = [record.get(field, "") for field in POSE_FIELDS]
    if not all(value != "" for value in values):
        return None
    return tuple(float(value) for value in values)


def assign_source_poses(
    features: Iterable[np.ndarray],
    records: Iterable[dict[str, Any]],
    render_features: list[np.ndarray],
    render_poses: list[tuple[float, float, float]],
) -> list[tuple[float, float, float]]:
    """Use exact canonical cosine for every unknown real/drawing pose.

    A render-free build (real-silhouette-only bank) has no pose anchors, so
    unknown poses fall back to (0, 0, 0) and are marked as unassigned.
    """
    render_matrix = (np.stack(render_features).astype(np.float32)
                     if render_features else None)
    poses: list[tuple[float, float, float]] = []
    for feature, record in zip(features, records):
        pose = _pose_from_record(record)
        if pose is None:
            if render_matrix is None:
                pose = (0.0, 0.0, 0.0)
                record["pose_source"] = "unassigned_no_renders"
            else:
                nearest = int(np.argmax(render_matrix @ feature))
                pose = render_poses[nearest]
                record["pose_source"] = "exact_render_cosine"
            record["yaw_deg"], record["pitch_deg"], record["roll_deg"] = pose
        poses.append(pose)
    return poses


def dedupe(
    F: np.ndarray,
    thresh: float = 0.9999,
    report: float = 0.995,
) -> list[int]:
    """Drop rows whose canonical cosine vs an earlier kept row reaches thresh."""
    kept, _ = dedupe_with_aliases(F, [{} for _ in range(len(F))],
                                  thresh=thresh, report=report)
    return kept


def validate_unique_memory_ids(records: list[dict[str, Any]]) -> None:
    """Require one globally unique, non-empty ID before any dedupe occurs."""
    first_positions: dict[str, int] = {}
    for position, record in enumerate(records):
        memory_id = str(record.get("memory_id", "")).strip()
        if not memory_id:
            raise ValueError(
                f"memory at combined position {position} has an empty memory_id")
        if memory_id in first_positions:
            first = first_positions[memory_id]
            raise ValueError(
                f"duplicate memory_id {memory_id!r} across combined bank "
                f"positions {first} and {position}")
        first_positions[memory_id] = position


def dedupe_with_aliases(
    F: np.ndarray,
    records: list[dict[str, Any]],
    *,
    thresh: float = 0.9999,
    report: float = 0.995,
    prune_thresh: float | None = None,
    prunable: list[bool] | None = None,
) -> tuple[list[int], list[list[dict[str, Any]]]]:
    """Dedupe canonical rows and retain every dropped provenance alias.

    ``prune_thresh`` enables an additional aggressive pass: a row flagged in
    ``prunable`` is dropped (aliased to its nearest kept prunable row) when
    its canonical cosine against any kept prunable row reaches the threshold.
    Non-prunable rows are only ever subject to the near-exact ``thresh``.
    """
    if len(F) != len(records):
        raise ValueError("features and provenance records must have equal length")
    if not (0.0 <= report <= thresh <= 1.0):
        raise ValueError("dedupe thresholds must satisfy 0 <= report <= thresh <= 1")
    if prune_thresh is not None:
        if not (0.0 < prune_thresh <= thresh):
            raise ValueError(
                "prune threshold must satisfy 0 < prune_thresh <= thresh")
        if prunable is None or len(prunable) != len(F):
            raise ValueError(
                "prune_thresh requires one prunable flag per feature row")
    kept: list[int] = []
    kept_prunable: list[bool] = []
    aliases: list[list[dict[str, Any]]] = []
    near = 0
    pruned = 0
    for i, feature in enumerate(F):
        if kept:
            similarities = F[kept] @ feature
            best_position = int(np.argmax(similarities))
            maximum = float(similarities[best_position])
            if maximum >= thresh:
                aliases[best_position].append(dict(records[i]))
                continue
            if prune_thresh is not None and prunable[i]:
                candidates = np.flatnonzero(kept_prunable)
                if len(candidates):
                    best_candidate = int(
                        candidates[np.argmax(similarities[candidates])])
                    if float(similarities[best_candidate]) >= prune_thresh:
                        aliases[best_candidate].append(dict(records[i]))
                        pruned += 1
                        continue
            if maximum >= report:
                near += 1
        kept.append(i)
        kept_prunable.append(bool(prunable[i]) if prunable is not None
                             else False)
        aliases.append([])
    print(
        f"dedupe: kept {len(kept)}/{len(F)} "
        f"({len(F) - len(kept) - pruned} exact dupes dropped, "
        f"{pruned} pruned >= {prune_thresh}, "
        f"{near} near-dupes >= {report} kept)"
    )
    return kept, aliases


def _alias_projection(record: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "memory_id", "family", "class_id", "variant", "asset_id",
        "source_group", "split", "mesh_id", "accepted", "quality",
        "pose_confidence", "parent_id", "aug_mode", "intended_use",
        "bank_inclusion_authorized", *SOURCE_BINDING_FIELDS, "source",
        "mask_path",
        "source_file_sha256", "canonical_sha256", "yaw_deg", "pitch_deg",
        "roll_deg", "pose_source",
    )
    return {field: record.get(field, "") for field in fields}


def _bank_metadata(records: list[dict[str, Any]],
                   aliases: list[list[dict[str, Any]]],
                   build_config_sha256: str) -> dict[str, np.ndarray]:
    text_fields = (
        "memory_id", "family", "class_id", "variant", "asset_id",
        "source_group", "split", "mesh_id", "accepted", "quality",
        "pose_confidence", "parent_id", "aug_mode", "canonical_sha256",
    )
    metadata = {
        field: np.asarray([str(record.get(field, "")) for record in records],
                          dtype=np.str_)
        for field in text_fields
    }
    metadata["alias_count"] = np.asarray([len(group) for group in aliases],
                                          dtype=np.int32)
    metadata["alias_memory_ids"] = np.asarray([
        _stable_json([str(alias.get("memory_id", "")) for alias in group])
        for group in aliases
    ], dtype=np.str_)
    metadata["alias_source_groups"] = np.asarray([
        _stable_json(sorted({str(alias.get("source_group", ""))
                             for alias in group
                             if alias.get("source_group", "")}))
        for group in aliases
    ], dtype=np.str_)
    metadata["build_config_sha256"] = np.asarray(
        [build_config_sha256] * len(records), dtype=np.str_)
    return metadata


def _write_output_manifest(
    path: os.PathLike[str] | str,
    *,
    records: list[dict[str, Any]],
    aliases: list[list[dict[str, Any]]],
    representation: str,
    gamma: float,
    bank_path: Path,
    bank_sha256: str,
    build_config_sha256: str,
    source_manifest_path: str,
    source_manifest_sha256: str,
    build_config: dict[str, Any],
    memory_dim: int,
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS,
                                extrasaction="ignore")
        writer.writeheader()
        for index, (record, alias_group) in enumerate(zip(records, aliases)):
            projected_aliases = [_alias_projection(alias)
                                 for alias in alias_group]
            row = dict(record)
            row.update({
                "index": index,
                "schema_version": build_config["schema_version"],
                "representation": representation,
                "gamma": gamma,
                "canon": CANON,
                "clean": str(build_config["clean"]).lower(),
                "include_aug": str(build_config["include_aug"]).lower(),
                "rff_dim": build_config["rff_dim"],
                "rff_seed": build_config["rff_seed"],
                "renders_dir": build_config["renders_dir"],
                "render_manifest_sha256":
                    build_config["render_manifest_sha256"],
                "retained_memory_count":
                    build_config["retained_memories"],
                "memory_dim": memory_dim,
                "bank_path": str(bank_path),
                "bank_sha256": bank_sha256,
                "build_config_sha256": build_config_sha256,
                "source_manifest_path": source_manifest_path,
                "source_manifest_sha256": source_manifest_sha256,
                "alias_count": len(projected_aliases),
                "alias_memory_ids": _stable_json([
                    alias["memory_id"] for alias in projected_aliases
                ]),
                "aliases_json": _stable_json(projected_aliases),
            })
            writer.writerow(row)


def _verify_saved_bank(
    bank_path: Path,
    *,
    expected_representation: str,
    expected_memories: np.ndarray,
    expected_canonical: np.ndarray,
    expected_poses: np.ndarray,
    expected_sources: np.ndarray,
    records: list[dict[str, Any]],
) -> Bank:
    """Reload and verify the artifact; raise so the CLI exits nonzero."""
    loaded = Bank.load(bank_path)
    if loaded.representation != expected_representation:
        raise RuntimeError(
            "self-verification failed: representation changed on reload")
    if loaded.M.shape != expected_memories.shape:
        raise RuntimeError("self-verification failed: memory shape mismatch")
    tolerance = 1e-6 if expected_representation == "exact_cosine" else 8e-4
    if not np.allclose(loaded.M, expected_memories, rtol=tolerance,
                       atol=tolerance):
        raise RuntimeError("self-verification failed: memory values mismatch")
    if not np.array_equal(loaded.poses, expected_poses):
        raise RuntimeError("self-verification failed: pose mismatch")
    if not np.array_equal(loaded.sources.astype(str),
                          expected_sources.astype(str)):
        raise RuntimeError("self-verification failed: source mismatch")
    if list(loaded.metadata.get("memory_id", ())) != [
        record["memory_id"] for record in records
    ]:
        raise RuntimeError("self-verification failed: memory_id metadata mismatch")

    # Exercise the public scoring path after reload using a real source mask.
    first_mask = _mask_from_path(records[0]["mask_path"])
    scores = loaded.score_vector(first_mask)
    if (scores is None or scores.shape != (len(records),)
            or not np.isfinite(scores).all()):
        raise RuntimeError("self-verification failed: score_vector invalid")

    similarities = loaded.M @ loaded.M.T
    np.fill_diagonal(similarities, -np.inf)
    runner = similarities.argmax(axis=1)
    runner_sim = similarities[np.arange(len(loaded.M)), runner]
    tied = runner_sim >= 1.0 - 1e-4
    input_cos = np.einsum("nd,nd->n", expected_canonical,
                          expected_canonical[runner])
    bad = tied & (input_cos < 0.9999)
    print(
        f"self-retrieval: {int(tied.sum())} pose-equivalent ties, "
        f"{int(bad.sum())} invalid ties: "
        f"{'PASS' if not bad.any() else 'FAIL'}"
    )
    if bad.any():
        raise RuntimeError(
            "self-verification failed: non-duplicate self-retrieval ties")
    return loaded


def _default_manifest_out(bank_path: Path) -> Path:
    return bank_path.with_suffix(".manifest.csv")


def build(args: argparse.Namespace) -> tuple[Path, Path]:
    requested_mesh_id = (str(args.mesh_id).strip()
                         if args.mesh_id is not None else "")
    if args.clean and args.reals:
        raise ValueError(
            "--clean forbids legacy --reals; use --source-manifest with "
            "explicit acceptance and provenance")
    if args.clean and requested_mesh_id in {"", "legacy_mesh"}:
        raise ValueError(
            "--clean requires an explicit stable --mesh-id; legacy_mesh is "
            "only the legacy-mode fallback")
    mesh_id = requested_mesh_id or "legacy_mesh"

    requested_bank_path = Path(args.out).resolve()
    requested_manifest_out = (
        Path(args.manifest_out).resolve()
        if args.manifest_out
        else _default_manifest_out(requested_bank_path)
    )
    protected_inputs = [
        Path(getattr(args, "renders_dir", paths.RENDERS_DIR)).resolve()
    ]
    requested_source_manifest = getattr(args, "source_manifest", None)
    if requested_source_manifest:
        protected_inputs.append(Path(requested_source_manifest).resolve())
    requested_asset_registry = getattr(args, "asset_registry", None)
    if requested_asset_registry:
        protected_inputs.append(Path(requested_asset_registry).resolve())
    protected_inputs.extend(
        Path(directory).resolve() for directory in getattr(args, "reals", ())
    )
    bank_path, manifest_out = assert_safe_output_paths(
        (requested_bank_path, requested_manifest_out),
        role="memory-bank candidate output",
        protected_artifacts=protected_inputs,
    )
    bank_path.parent.mkdir(parents=True, exist_ok=True)

    if getattr(args, "no_renders", False):
        if args.clean:
            raise ValueError("--clean requires render memories")
        render_feats, render_poses, render_masks, render_records = (
            [], [], [], [])
        print("skipping renders (--no-renders: reals-only bank)")
    else:
        print("loading renders...")
        render_feats, render_poses, render_masks, render_records = (
            load_renders(args.renders_dir, mesh_id=mesh_id))
    feats = list(render_feats)
    poses = list(render_poses)
    records = list(render_records)

    include_aug = not args.no_aug and not args.clean
    if include_aug:
        print("building degraded-render augmentations...")
        aug_feats, aug_poses, aug_records = aug_features(render_masks)
        feats.extend(aug_feats)
        poses.extend(aug_poses)
        records.extend(aug_records)
        print(
            f"  {len(aug_feats)} aug memories "
            f"({len(aug_feats) // len(AUG_MODES)} poses x {AUG_MODES})"
        )

    source_manifest_path = ""
    source_manifest_sha256 = ""
    if args.source_manifest:
        source_path = Path(args.source_manifest).resolve()
        source_manifest_path = str(source_path)
        source_manifest_sha256 = _sha256_file(source_path)
        source_feats, source_records, counts = load_source_manifest(
            source_path,
            asset_registry=requested_asset_registry,
        )
        source_poses = assign_source_poses(
            source_feats, source_records, render_feats, render_poses)
        feats.extend(source_feats)
        poses.extend(source_poses)
        records.extend(source_records)
        print(
            "  reviewed sources: "
            f"{counts['included']} included, {counts['rejected']} rejected, "
            f"{counts['wrong_class']} wrong-class, "
            f"{counts['non_bank_split']} non-bank split"
        )

    legacy_feats, legacy_records = load_reals(args.reals)
    if legacy_feats:
        legacy_poses = assign_source_poses(
            legacy_feats, legacy_records, render_feats, render_poses)
        feats.extend(legacy_feats)
        poses.extend(legacy_poses)
        records.extend(legacy_records)
        print(
            f"  {len(legacy_feats)} legacy real silhouettes from "
            f"{len(args.reals)} dir(s)"
        )

    if not feats:
        raise ValueError("cannot build an empty bank")
    validate_unique_memory_ids(records)
    feature_matrix = np.stack(feats).astype(np.float32)
    render_dedupe_threshold = getattr(args, "render_dedupe_threshold", None)
    if render_dedupe_threshold is not None:
        render_dedupe_threshold = float(render_dedupe_threshold)
        prunable = [record.get("family") in ("render", "render_aug")
                    for record in records]
        kept, aliases = dedupe_with_aliases(
            feature_matrix, records,
            prune_thresh=render_dedupe_threshold, prunable=prunable)
    else:
        kept, aliases = dedupe_with_aliases(feature_matrix, records)
    feature_matrix = feature_matrix[kept]
    poses_array = np.asarray([poses[index] for index in kept],
                             dtype=np.float32)
    kept_records = [records[index] for index in kept]
    sources = np.asarray([_source_label(record) for record in kept_records],
                         dtype=np.str_)

    config = {
        "schema_version": 1,
        "representation": args.representation,
        "gamma": float(args.gamma),
        "rff_dim": int(args.rff_dim),
        "rff_seed": int(args.rff_seed),
        "canon": CANON,
        "clean": bool(args.clean),
        "include_aug": include_aug,
        "aug_modes": list(AUG_MODES) if include_aug else [],
        "mesh_id": mesh_id,
        "renders_dir": str(Path(args.renders_dir).resolve()),
        "render_manifest_sha256": _sha256_file(
            Path(args.renders_dir) / "manifest.csv"),
        "source_manifest_path": source_manifest_path,
        "source_manifest_sha256": source_manifest_sha256,
        "dedupe_threshold": 0.9999,
        "dedupe_report_threshold": 0.995,
        "render_dedupe_threshold": render_dedupe_threshold,
        "retained_memories": len(feature_matrix),
    }
    build_config_sha256 = _config_sha256(config)
    metadata = _bank_metadata(kept_records, aliases, build_config_sha256)

    if args.representation == "exact_cosine":
        encoder = None
        memories = feature_matrix
    else:
        encoder = RFFEncoder(dim=args.rff_dim, gamma=args.gamma,
                             seed=args.rff_seed)
        memories = encoder.encode(feature_matrix).astype(np.float32)

    print(
        f"building {len(memories)} {args.representation} memories "
        f"({memories.shape[1]} dimensions)..."
    )
    bank = Bank(
        memories,
        poses_array,
        encoder=encoder,
        sources=sources,
        representation=args.representation,
        gamma=args.gamma,
        metadata=metadata,
    )
    bank.save(bank_path)
    _verify_saved_bank(
        bank_path,
        expected_representation=args.representation,
        expected_memories=memories,
        expected_canonical=feature_matrix,
        expected_poses=poses_array,
        expected_sources=sources,
        records=kept_records,
    )

    bank_sha256 = _sha256_file(bank_path)
    _write_output_manifest(
        manifest_out,
        records=kept_records,
        aliases=aliases,
        representation=args.representation,
        gamma=args.gamma,
        bank_path=bank_path,
        bank_sha256=bank_sha256,
        build_config_sha256=build_config_sha256,
        source_manifest_path=source_manifest_path,
        source_manifest_sha256=source_manifest_sha256,
        build_config=config,
        memory_dim=memories.shape[1],
    )

    family_counts: dict[str, int] = {}
    for source in sources:
        family_counts[str(source)] = family_counts.get(str(source), 0) + 1
    print(
        f"bank saved: {bank_path} ({memories.shape[0]} memories x "
        f"{memories.shape[1]} dims, {bank_path.stat().st_size / 1e6:.1f} MB)"
    )
    print(f"manifest saved: {manifest_out}")
    print("families:", family_counts)
    return bank_path, manifest_out


__all__ = [
    "AUG_MODES",
    "AUG_ROLL_STEP",
    "AUG_YAW_STEP",
    "BANK_SPLITS",
    "INCLUDED_REQUIRED_FIELDS",
    "OUTPUT_FIELDS",
    "POSE_FIELDS",
    "SOURCE_FAMILIES",
    "SOURCE_MANIFEST_FIELDS",
    "TARGET_CLASS_ID",
    "assign_source_poses",
    "aug_features",
    "build",
    "dedupe",
    "dedupe_with_aliases",
    "degrade",
    "load_reals",
    "load_renders",
    "load_source_manifest",
    "validate_unique_memory_ids",
]
