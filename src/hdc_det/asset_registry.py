"""Strict provenance registry for Shahed-136 source assets.

The evaluation corpus registry records clips that have already entered the
pipeline.  This module sits one step earlier: it records every downloaded open
asset (or rights-restricted research asset) before that asset may contribute a
mesh, render, mask, or benchmark sample.

Registries are deliberately boring CSV or JSONL files.  Every column is
required, paths are portable and confined below the registry directory, and
the local bytes are bound by SHA-256.  Loading always verifies hashes by
default.  ``AssetRecord`` is frozen so provenance cannot be mutated by callers;
changing an asset means registering a new ``asset_id``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlsplit


SCHEMA_VERSION = 1

ASSET_FIELDS = (
    "schema_version",
    "asset_id",
    "source_url",
    "source_type",
    "license_id",
    "license_status",
    "attribution",
    "local_path",
    "sha256",
    "airframe_identity",
    "role",
    "source_group",
    "mesh_lineage",
    "review_status",
    "identity_status",
    "redistributability_tier",
    "reviewer_id",
    "reviewed_at",
    "notes",
)

# These fields describe the source bytes and their capture/geometry lineage.
# Review, identity, rights, and notes may become more precise over time, but a
# correction to immutable provenance requires a new asset_id.
IMMUTABLE_PROVENANCE_FIELDS = (
    "source_url",
    "source_type",
    "local_path",
    "sha256",
    "source_group",
    "mesh_lineage",
)

VALID_SOURCE_TYPES = frozenset(
    {
        "archive",
        "dataset",
        "document",
        "image",
        "mesh",
        "technical_drawing",
        "video",
    }
)
VALID_LICENSE_STATUSES = frozenset(
    {"verified", "publisher_declared", "unverified", "unknown"}
)
VALID_ROLES = frozenset({"positive", "negative", "reference"})
VALID_REVIEW_STATUSES = frozenset({"pending", "accepted", "rejected"})
VALID_IDENTITY_STATUSES = frozenset(
    {"unreviewed", "confirmed", "probable", "uncertain", "not_applicable"}
)
VALID_REDISTRIBUTABILITY_TIERS = frozenset(
    {
        "open_redistributable",
        "conditional_redistributable",
        "research_only",
        "metadata_only",
    }
)

TARGET_IDENTITY = "shahed_136"
NOT_APPLICABLE = "not_applicable"
UNKNOWN_LICENSE_ID = "LicenseRef-Unknown"

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_LICENSE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+:-]*$")
_HEX64_LOWER = re.compile(r"^[0-9a-f]{64}$")


class AssetRegistryError(ValueError):
    """Raised when asset provenance fails closed validation."""


@dataclass(frozen=True, slots=True)
class AssetRecord:
    """One immutable, hash-bound source asset."""

    schema_version: int
    asset_id: str
    source_url: str
    source_type: str
    license_id: str
    license_status: str
    attribution: str
    local_path: str
    sha256: str
    airframe_identity: str
    role: str
    source_group: str
    mesh_lineage: str
    review_status: str
    identity_status: str
    redistributability_tier: str
    reviewer_id: str
    reviewed_at: str
    notes: str

    def to_dict(self) -> dict[str, Any]:
        """Return a schema-ordered plain mapping suitable for serialization."""

        values = asdict(self)
        return {field: values[field] for field in ASSET_FIELDS}


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Compute a file's SHA-256 without loading it all into memory."""

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_text(value: Any, *, field: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise AssetRegistryError(f"{field} must be a string")
    if value != value.strip():
        raise AssetRegistryError(f"{field} must not have surrounding whitespace")
    if not value and not allow_empty:
        raise AssetRegistryError(f"{field} is required")
    if "\x00" in value:
        raise AssetRegistryError(f"{field} must not contain NUL bytes")
    return value


def _safe_id(value: Any, *, field: str) -> str:
    value = _strict_text(value, field=field)
    if not _SAFE_ID.fullmatch(value):
        raise AssetRegistryError(
            f"{field} must match {_SAFE_ID.pattern!r}, got {value!r}"
        )
    return value


def _enum(value: Any, *, field: str, valid: frozenset[str]) -> str:
    value = _strict_text(value, field=field)
    if value not in valid:
        raise AssetRegistryError(
            f"{field} must be one of {sorted(valid)}, got {value!r}"
        )
    return value


def _schema_version(value: Any) -> int:
    if isinstance(value, bool):
        raise AssetRegistryError("schema_version must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise AssetRegistryError("schema_version must be an integer") from exc
    if str(value) != str(parsed):
        raise AssetRegistryError("schema_version must use canonical integer syntax")
    if parsed != SCHEMA_VERSION:
        raise AssetRegistryError(
            f"unsupported schema_version {parsed}; expected {SCHEMA_VERSION}"
        )
    return parsed


def _source_url(value: Any) -> str:
    value = _strict_text(value, field="source_url")
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise AssetRegistryError("source_url must be an absolute HTTP(S) URL")
    if parsed.username is not None or parsed.password is not None:
        raise AssetRegistryError("source_url must not contain credentials")
    if parsed.fragment:
        raise AssetRegistryError(
            "source_url must be a canonical asset/landing URL without a fragment"
        )
    return value


def _iso8601_with_timezone(value: Any, *, field: str) -> str:
    value = _strict_text(value, field=field)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise AssetRegistryError(f"{field} must be ISO-8601, got {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise AssetRegistryError(f"{field} must include a UTC offset")
    return value


def _local_asset(
    value: Any, *, registry_root: Path, expected_sha256: str
) -> str:
    value = _strict_text(value, field="local_path")
    if "\\" in value:
        raise AssetRegistryError("local_path must use portable '/' separators")
    relative = Path(value)
    if relative.is_absolute():
        raise AssetRegistryError("local_path must be relative to the registry")
    root = registry_root.resolve()
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise AssetRegistryError(
            f"local_path escapes the registry directory: {value!r}"
        ) from exc
    if not resolved.is_file():
        raise AssetRegistryError(f"local asset does not exist: {resolved}")
    actual = sha256_file(resolved)
    if actual != expected_sha256:
        raise AssetRegistryError(
            f"sha256 mismatch for {value!r}: registry={expected_sha256}, "
            f"actual={actual}"
        )
    return relative.as_posix()


def _require_exact_fields(mapping: Mapping[str, Any], *, location: str) -> None:
    actual = set(mapping)
    expected = set(ASSET_FIELDS)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise AssetRegistryError(
            f"{location} schema mismatch: missing={missing}, extra={extra}"
        )


def _validate_cross_fields(record: AssetRecord) -> None:
    if record.license_status == "unknown":
        if record.license_id != UNKNOWN_LICENSE_ID:
            raise AssetRegistryError(
                f"unknown license_status requires {UNKNOWN_LICENSE_ID!r}"
            )
        if record.redistributability_tier not in {
            "research_only",
            "metadata_only",
        }:
            raise AssetRegistryError(
                "unknown licensing may not be marked redistributable"
            )
    elif record.license_id == UNKNOWN_LICENSE_ID:
        raise AssetRegistryError(
            f"{UNKNOWN_LICENSE_ID!r} requires unknown license_status"
        )

    if record.redistributability_tier in {
        "open_redistributable",
        "conditional_redistributable",
    } and record.license_status not in {"verified", "publisher_declared"}:
        raise AssetRegistryError(
            "redistributable assets require verified or publisher-declared licensing"
        )

    reviewed = record.review_status in {"accepted", "rejected"}
    if reviewed:
        if not record.reviewer_id:
            raise AssetRegistryError(
                f"{record.review_status} review requires reviewer_id"
            )
        _iso8601_with_timezone(record.reviewed_at, field="reviewed_at")
    elif record.reviewer_id or record.reviewed_at:
        raise AssetRegistryError(
            "pending review must not claim reviewer_id or reviewed_at"
        )

    if record.review_status == "accepted" and record.identity_status not in {
        "confirmed",
        "not_applicable",
    }:
        raise AssetRegistryError(
            "accepted assets require confirmed or not_applicable identity_status"
        )

    if record.role == "positive":
        if record.airframe_identity != TARGET_IDENTITY:
            raise AssetRegistryError(
                f"positive assets must identify {TARGET_IDENTITY!r}"
            )
        if record.review_status == "accepted" and record.identity_status != "confirmed":
            raise AssetRegistryError(
                "accepted positive assets require confirmed identity"
            )
    elif record.role == "negative":
        if record.airframe_identity in {TARGET_IDENTITY, NOT_APPLICABLE}:
            raise AssetRegistryError(
                "negative assets must identify a non-target airframe/object"
            )
        if record.review_status == "accepted" and record.identity_status != "confirmed":
            raise AssetRegistryError(
                "accepted negative assets require confirmed non-target identity"
            )

    if record.identity_status == "not_applicable":
        if record.role != "reference" or record.airframe_identity != NOT_APPLICABLE:
            raise AssetRegistryError(
                "not_applicable identity is valid only for reference assets"
            )
    elif record.airframe_identity == NOT_APPLICABLE:
        raise AssetRegistryError(
            "not_applicable airframe_identity requires not_applicable identity_status"
        )

    if record.source_type == "mesh" and record.mesh_lineage == NOT_APPLICABLE:
        raise AssetRegistryError("mesh assets require a concrete mesh_lineage")


def validate_asset_record(
    mapping: Mapping[str, Any],
    *,
    registry_root: str | os.PathLike[str],
    location: str = "asset record",
) -> AssetRecord:
    """Validate and hash-check one row, returning an immutable record."""

    if not isinstance(mapping, Mapping):
        raise AssetRegistryError(f"{location} must be an object")
    _require_exact_fields(mapping, location=location)

    expected_sha = _strict_text(mapping["sha256"], field="sha256")
    if not _HEX64_LOWER.fullmatch(expected_sha):
        raise AssetRegistryError("sha256 must be 64 lowercase hexadecimal characters")

    license_id = _strict_text(mapping["license_id"], field="license_id")
    if (
        not _LICENSE_ID.fullmatch(license_id)
        or license_id.lower() in {"unknown", "none", "n/a", "na", "tbd", "custom"}
    ):
        raise AssetRegistryError(
            "license_id must be an SPDX identifier or a LicenseRef-* identifier"
        )

    reviewer_id = _strict_text(
        mapping["reviewer_id"], field="reviewer_id", allow_empty=True
    )
    reviewed_at = _strict_text(
        mapping["reviewed_at"], field="reviewed_at", allow_empty=True
    )
    notes = _strict_text(mapping["notes"], field="notes", allow_empty=True)

    record = AssetRecord(
        schema_version=_schema_version(mapping["schema_version"]),
        asset_id=_safe_id(mapping["asset_id"], field="asset_id"),
        source_url=_source_url(mapping["source_url"]),
        source_type=_enum(
            mapping["source_type"], field="source_type", valid=VALID_SOURCE_TYPES
        ),
        license_id=license_id,
        license_status=_enum(
            mapping["license_status"],
            field="license_status",
            valid=VALID_LICENSE_STATUSES,
        ),
        attribution=_strict_text(mapping["attribution"], field="attribution"),
        local_path=_local_asset(
            mapping["local_path"],
            registry_root=Path(registry_root),
            expected_sha256=expected_sha,
        ),
        sha256=expected_sha,
        airframe_identity=_safe_id(
            mapping["airframe_identity"], field="airframe_identity"
        ),
        role=_enum(mapping["role"], field="role", valid=VALID_ROLES),
        source_group=_safe_id(mapping["source_group"], field="source_group"),
        mesh_lineage=_safe_id(mapping["mesh_lineage"], field="mesh_lineage"),
        review_status=_enum(
            mapping["review_status"],
            field="review_status",
            valid=VALID_REVIEW_STATUSES,
        ),
        identity_status=_enum(
            mapping["identity_status"],
            field="identity_status",
            valid=VALID_IDENTITY_STATUSES,
        ),
        redistributability_tier=_enum(
            mapping["redistributability_tier"],
            field="redistributability_tier",
            valid=VALID_REDISTRIBUTABILITY_TIERS,
        ),
        reviewer_id=reviewer_id,
        reviewed_at=reviewed_at,
        notes=notes,
    )
    _validate_cross_fields(record)
    return record


def _decode_json_object(text: str, *, location: str) -> Mapping[str, Any]:
    def pairs_hook(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
        keys = [key for key, _value in pairs]
        duplicates = sorted(key for key, count in Counter(keys).items() if count > 1)
        if duplicates:
            raise AssetRegistryError(
                f"{location} repeats JSON keys: {', '.join(duplicates)}"
            )
        return dict(pairs)

    try:
        value = json.loads(text, object_pairs_hook=pairs_hook)
    except json.JSONDecodeError as exc:
        raise AssetRegistryError(f"invalid JSON at {location}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise AssetRegistryError(f"{location} must contain one JSON object")
    return value


def _read_raw_records(path: Path) -> list[Mapping[str, Any]]:
    suffix = path.suffix.lower()
    try:
        data = path.read_bytes()
        text = data.decode("utf-8-sig")
    except OSError as exc:
        raise AssetRegistryError(f"cannot read registry {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise AssetRegistryError(f"registry is not UTF-8: {path}") from exc

    if suffix == ".csv":
        reader = csv.DictReader(io.StringIO(text, newline=""))
        fields = list(reader.fieldnames or [])
        if not fields:
            raise AssetRegistryError(f"CSV has no header: {path}")
        duplicates = sorted(
            field for field, count in Counter(fields).items() if count > 1
        )
        if duplicates:
            raise AssetRegistryError(
                "CSV header repeats fields: " + ", ".join(duplicates)
            )
        if tuple(fields) != ASSET_FIELDS:
            missing = sorted(set(ASSET_FIELDS) - set(fields))
            extra = sorted(set(fields) - set(ASSET_FIELDS))
            raise AssetRegistryError(
                "CSV header must exactly match schema order: "
                f"missing={missing}, extra={extra}"
            )
        rows: list[Mapping[str, Any]] = []
        for line_no, row in enumerate(reader, start=2):
            if None in row:
                raise AssetRegistryError(f"extra CSV values at {path}:{line_no}")
            rows.append(row)
        return rows

    if suffix in {".jsonl", ".ndjson"}:
        rows = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            rows.append(
                _decode_json_object(line, location=f"{path}:{line_no}")
            )
        return rows

    raise AssetRegistryError("registry extension must be .csv, .jsonl, or .ndjson")


def load_asset_registry(path: str | os.PathLike[str]) -> tuple[AssetRecord, ...]:
    """Load, strictly validate, hash-check, and deterministically order a registry."""

    registry_path = Path(path).resolve()
    raw_records = _read_raw_records(registry_path)
    if not raw_records:
        raise AssetRegistryError("asset registry is empty")

    records: list[AssetRecord] = []
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    for ordinal, mapping in enumerate(raw_records, start=1):
        record = validate_asset_record(
            mapping,
            registry_root=registry_path.parent,
            location=f"record {ordinal}",
        )
        if record.asset_id in seen_ids:
            raise AssetRegistryError(f"duplicate asset_id {record.asset_id!r}")
        if record.local_path in seen_paths:
            raise AssetRegistryError(f"duplicate local_path {record.local_path!r}")
        seen_ids.add(record.asset_id)
        seen_paths.add(record.local_path)
        records.append(record)
    return tuple(sorted(records, key=lambda record: record.asset_id))


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def write_asset_registry(
    path: str | os.PathLike[str],
    records: Iterable[AssetRecord | Mapping[str, Any]],
    *,
    overwrite: bool = False,
) -> None:
    """Validate and atomically write a canonical CSV or JSONL registry.

    Local paths are interpreted relative to the output registry, so moving a
    registry to a different directory requires moving/rebasing its assets too.
    Existing files are refused unless ``overwrite=True`` is explicit.
    """

    destination = Path(path).resolve()
    existing_by_id: dict[str, AssetRecord] = {}
    if destination.exists():
        if not overwrite:
            raise AssetRegistryError(f"refusing to overwrite registry: {destination}")
        existing_by_id = {
            record.asset_id: record for record in load_asset_registry(destination)
        }

    validated: list[AssetRecord] = []
    for ordinal, value in enumerate(records, start=1):
        mapping = value.to_dict() if isinstance(value, AssetRecord) else value
        validated.append(
            validate_asset_record(
                mapping,
                registry_root=destination.parent,
                location=f"record {ordinal}",
            )
        )
    if not validated:
        raise AssetRegistryError("asset registry is empty")
    if len({record.asset_id for record in validated}) != len(validated):
        raise AssetRegistryError("duplicate asset_id in output registry")
    if len({record.local_path for record in validated}) != len(validated):
        raise AssetRegistryError("duplicate local_path in output registry")
    for record in validated:
        existing = existing_by_id.get(record.asset_id)
        if existing is None:
            continue
        changed = [
            field
            for field in IMMUTABLE_PROVENANCE_FIELDS
            if getattr(existing, field) != getattr(record, field)
        ]
        if changed:
            raise AssetRegistryError(
                f"asset_id {record.asset_id!r} changes immutable provenance "
                f"fields: {', '.join(changed)}; register a new asset_id"
            )
    validated.sort(key=lambda record: record.asset_id)

    suffix = destination.suffix.lower()
    if suffix == ".csv":
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=ASSET_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(record.to_dict() for record in validated)
        content = buffer.getvalue()
    elif suffix in {".jsonl", ".ndjson"}:
        content = "".join(
            json.dumps(
                record.to_dict(),
                ensure_ascii=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
            for record in validated
        )
    else:
        raise AssetRegistryError(
            "registry extension must be .csv, .jsonl, or .ndjson"
        )
    _atomic_write(destination, content)


def registry_summary(records: Sequence[AssetRecord]) -> dict[str, Any]:
    """Return compact, deterministic counts for CLI/reporting use."""

    def counts(field: str) -> dict[str, int]:
        values = Counter(getattr(record, field) for record in records)
        return dict(sorted(values.items()))

    return {
        "valid": True,
        "schema_version": SCHEMA_VERSION,
        "asset_count": len(records),
        "source_group_count": len({record.source_group for record in records}),
        "mesh_lineage_count": len(
            {
                record.mesh_lineage
                for record in records
                if record.mesh_lineage != NOT_APPLICABLE
            }
        ),
        "roles": counts("role"),
        "review_statuses": counts("review_status"),
        "redistributability_tiers": counts("redistributability_tier"),
    }


def load_positive_mesh_index(
    registry_path: str | os.PathLike[str],
) -> tuple[Path, dict[str, AssetRecord]]:
    """Load a trusted registry and index assets eligible for mesh binding.

    Eligibility is deliberately stricter than general registry validity.  A
    render sweep may claim an ``asset_id`` only when that exact local byte
    stream is an accepted, confirmed Shahed-136 positive mesh with usable
    redistribution rights.
    """

    path = Path(registry_path).expanduser().resolve()
    records = load_asset_registry(path)
    eligible: dict[str, AssetRecord] = {}
    for record in records:
        if (
            record.source_type == "mesh"
            and record.role == "positive"
            and record.airframe_identity == TARGET_IDENTITY
            and record.review_status == "accepted"
            and record.identity_status == "confirmed"
            and record.redistributability_tier
            in {"open_redistributable", "conditional_redistributable"}
        ):
            eligible[record.asset_id] = record
    return path, eligible


def validate_positive_mesh_binding(
    assets: Mapping[str, AssetRecord],
    *,
    asset_id: str,
    mesh_lineage: str,
    model_sha256: str,
    location: str,
) -> AssetRecord:
    """Bind a render assertion to one reviewed registry asset."""

    record = assets.get(asset_id)
    if record is None:
        raise AssetRegistryError(
            f"{location}: asset_id {asset_id!r} is not an accepted, confirmed "
            "redistributable Shahed-136 mesh"
        )
    if record.mesh_lineage != mesh_lineage:
        raise AssetRegistryError(
            f"{location}: mesh_lineage mismatch for {asset_id!r}: "
            f"registry={record.mesh_lineage!r}, render={mesh_lineage!r}"
        )
    if record.sha256 != model_sha256:
        raise AssetRegistryError(
            f"{location}: model SHA-256 mismatch for {asset_id!r}: "
            f"registry={record.sha256}, render={model_sha256}"
        )
    return record


def load_positive_source_index(
    registry_path: str | os.PathLike[str],
) -> tuple[Path, dict[str, AssetRecord]]:
    """Index reviewed source assets eligible to parent positive masks.

    Real masks must point to accepted source photographs.  Drawing masks may
    point to an accepted technical reference, but a drawing is never silently
    treated as an independent real observation.
    """

    path = Path(registry_path).expanduser().resolve()
    records = load_asset_registry(path)
    eligible: dict[str, AssetRecord] = {}
    for record in records:
        real_source = (
            record.source_type == "image" and record.role == "positive"
        )
        drawing_source = (
            record.source_type == "technical_drawing"
            and record.role in {"positive", "reference"}
        )
        if (
            (real_source or drawing_source)
            and record.airframe_identity == TARGET_IDENTITY
            and record.review_status == "accepted"
            and record.identity_status == "confirmed"
            and record.redistributability_tier
            in {"open_redistributable", "conditional_redistributable"}
        ):
            eligible[record.asset_id] = record
    return path, eligible


def validate_positive_source_binding(
    assets: Mapping[str, AssetRecord],
    *,
    asset_id: str,
    family: str,
    source_group: str,
    location: str,
) -> AssetRecord:
    """Bind a reviewed real/drawing mask row to its registered source bytes."""

    record = assets.get(asset_id)
    if record is None:
        raise AssetRegistryError(
            f"{location}: asset_id {asset_id!r} is not an accepted, confirmed "
            "redistributable Shahed-136 image or technical drawing"
        )
    normalized_family = family.strip().casefold()
    if normalized_family == "real":
        if record.source_type != "image" or record.role != "positive":
            raise AssetRegistryError(
                f"{location}: real memory must bind an accepted positive image"
            )
    elif normalized_family == "drawing":
        if record.source_type != "technical_drawing":
            raise AssetRegistryError(
                f"{location}: drawing memory must bind a technical drawing"
            )
    else:
        raise AssetRegistryError(
            f"{location}: unsupported positive source family {family!r}"
        )
    if record.source_group != source_group:
        raise AssetRegistryError(
            f"{location}: source_group mismatch for {asset_id!r}: "
            f"registry={record.source_group!r}, manifest={source_group!r}"
        )
    return record


__all__ = [
    "ASSET_FIELDS",
    "IMMUTABLE_PROVENANCE_FIELDS",
    "SCHEMA_VERSION",
    "AssetRecord",
    "AssetRegistryError",
    "load_asset_registry",
    "load_positive_mesh_index",
    "load_positive_source_index",
    "registry_summary",
    "sha256_file",
    "validate_asset_record",
    "validate_positive_mesh_binding",
    "validate_positive_source_binding",
    "write_asset_registry",
]
