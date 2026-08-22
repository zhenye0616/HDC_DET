"""Verified inputs for review-only still-image hard-negative staging.

The helpers in this module deliberately know nothing about a memory bank.
They bind manual box prompts to exact source bytes and preserve the source
group, license, and object class needed by later human review and evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
import math
from pathlib import Path
import re

from PIL import Image, UnidentifiedImageError


PROVENANCE_SCHEMA_VERSION = "1"
PROMPT_FIELDS = (
    "asset_id",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
)
REVIEW_LEDGER_FIELDS = (
    "segmentation_id",
    "asset_id",
    "mask_sha256",
    "review_status",
    "clean_full_planform",
    "diagnostic_role",
    "review_notes",
    "evaluation_inclusion_authorized",
    "bank_inclusion_authorized",
)
REVIEW_STATUSES = frozenset(
    {"visual_pass", "diagnostic_only", "visual_reject"}
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PROVENANCE_REQUIRED_FIELDS = (
    "schema_version",
    "asset_id",
    "local_path",
    "sha256",
    "byte_size",
    "width",
    "height",
    "mime_type",
    "object_class",
    "negative_kind",
    "source_group",
    "source_title",
    "landing_url",
    "original_url",
    "license_id",
    "license_url",
    "author",
    "identity_confidence",
    "view_quality",
    "expected_hardness",
)


@dataclass(frozen=True)
class HardNegativeSource:
    """One exact, licensed still-image confuser source."""

    asset_id: str
    path: Path
    local_path: str
    sha256: str
    byte_size: int
    width: int
    height: int
    mime_type: str
    object_class: str
    negative_kind: str
    source_group: str
    source_title: str
    landing_url: str
    original_url: str
    license_id: str
    license_url: str
    author: str
    identity_confidence: str
    view_quality: str
    expected_hardness: str


@dataclass(frozen=True)
class BoxPrompt:
    """Exactly one manually selected target box for one source asset."""

    asset_id: str
    bbox_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class HardNegativeReview:
    """One human decision cryptographically bound to a generated mask."""

    segmentation_id: str
    asset_id: str
    mask_sha256: str
    review_status: str
    clean_full_planform: bool
    diagnostic_role: str
    review_notes: str
    evaluation_inclusion_authorized: bool
    bank_inclusion_authorized: bool


def sha256_file(path: Path | str, *, chunk_size: int = 1024 * 1024) -> str:
    """Return a lowercase SHA-256 digest without loading a large source at once."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _required_text(row: dict[str, str], field: str, location: str) -> str:
    value = (row.get(field) or "").strip()
    if not value:
        raise ValueError(f"{location}: missing {field}")
    return value


def _strict_header(
    fieldnames: list[str] | None,
    *,
    required: tuple[str, ...],
    location: Path,
    exact: bool,
) -> None:
    fields = tuple(fieldnames or ())
    if len(fields) != len(set(fields)):
        raise ValueError(f"{location}: duplicate CSV column names")
    if exact and fields != required:
        raise ValueError(
            f"{location}: columns must be exactly {list(required)}, got {list(fields)}"
        )
    missing = set(required) - set(fields)
    if missing:
        raise ValueError(f"{location}: missing columns {sorted(missing)}")


def _safe_source_path(source_root: Path, relative_text: str, location: str) -> Path:
    relative = Path(relative_text)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"{location}: local_path must be a safe relative path")
    lexical = source_root / relative
    if lexical.is_symlink():
        raise ValueError(f"{location}: source image cannot be a symlink")
    resolved = lexical.resolve()
    try:
        resolved.relative_to(source_root)
    except ValueError as exc:
        raise ValueError(f"{location}: local_path escapes source_root") from exc
    if not resolved.is_file():
        raise ValueError(f"{location}: missing source image {relative_text!r}")
    return resolved


def _verify_raster_dimensions(source: HardNegativeSource, location: str) -> None:
    if source.mime_type == "image/svg+xml":
        return
    if not source.mime_type.startswith("image/"):
        raise ValueError(f"{location}: unsupported source MIME type {source.mime_type!r}")
    try:
        with Image.open(source.path) as image:
            actual_size = image.size
            image.verify()
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"{location}: source is not a decodable raster image") from exc
    if actual_size != (source.width, source.height):
        raise ValueError(
            f"{location}: decoded dimensions {actual_size} do not match "
            f"{(source.width, source.height)}"
        )


def load_verified_sources(
    provenance_csv: Path | str,
    *,
    source_root: Path | str,
) -> tuple[HardNegativeSource, ...]:
    """Load the registry and verify every listed source before prompt selection."""

    provenance = Path(provenance_csv).resolve()
    root = Path(source_root).resolve()
    if not provenance.is_file() or provenance.is_symlink():
        raise ValueError(f"invalid provenance CSV: {provenance}")
    records: list[HardNegativeSource] = []
    seen_ids: set[str] = set()
    with provenance.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _strict_header(
            reader.fieldnames,
            required=_PROVENANCE_REQUIRED_FIELDS,
            location=provenance,
            exact=False,
        )
        for line, row in enumerate(reader, start=2):
            location = f"{provenance}:{line}"
            if _required_text(row, "schema_version", location) != PROVENANCE_SCHEMA_VERSION:
                raise ValueError(f"{location}: unsupported provenance schema")
            asset_id = _required_text(row, "asset_id", location)
            if asset_id in seen_ids:
                raise ValueError(f"{location}: duplicate asset_id {asset_id!r}")
            seen_ids.add(asset_id)
            local_path = _required_text(row, "local_path", location)
            source_path = _safe_source_path(root, local_path, location)
            expected_sha = _required_text(row, "sha256", location)
            if _SHA256.fullmatch(expected_sha) is None:
                raise ValueError(f"{location}: invalid SHA-256")
            actual_sha = sha256_file(source_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"{location}: source hash mismatch; expected {expected_sha}, "
                    f"got {actual_sha}"
                )
            try:
                byte_size = int(_required_text(row, "byte_size", location))
                width = int(_required_text(row, "width", location))
                height = int(_required_text(row, "height", location))
            except ValueError as exc:
                raise ValueError(f"{location}: invalid integer metadata") from exc
            if byte_size <= 0 or width <= 0 or height <= 0:
                raise ValueError(f"{location}: non-positive size metadata")
            if source_path.stat().st_size != byte_size:
                raise ValueError(f"{location}: source byte_size does not match registry")
            source = HardNegativeSource(
                asset_id=asset_id,
                path=source_path,
                local_path=local_path,
                sha256=expected_sha,
                byte_size=byte_size,
                width=width,
                height=height,
                mime_type=_required_text(row, "mime_type", location),
                object_class=_required_text(row, "object_class", location),
                negative_kind=_required_text(row, "negative_kind", location),
                source_group=_required_text(row, "source_group", location),
                source_title=_required_text(row, "source_title", location),
                landing_url=_required_text(row, "landing_url", location),
                original_url=_required_text(row, "original_url", location),
                license_id=_required_text(row, "license_id", location),
                license_url=_required_text(row, "license_url", location),
                author=_required_text(row, "author", location),
                identity_confidence=_required_text(
                    row, "identity_confidence", location
                ),
                view_quality=_required_text(row, "view_quality", location),
                expected_hardness=_required_text(row, "expected_hardness", location),
            )
            _verify_raster_dimensions(source, location)
            records.append(source)
    if not records:
        raise ValueError(f"{provenance}: no source records")
    return tuple(records)


def load_box_prompts(
    prompts_csv: Path | str,
    sources: tuple[HardNegativeSource, ...],
) -> tuple[BoxPrompt, ...]:
    """Load a strict CSV containing one bounded target box per selected asset.

    A prompt CSV may intentionally select a subset of the verified registry.
    This supports staged review tiers without pretending each row is a new
    independent source group. Vector originals are rejected here: a rasterized
    derivative must first receive its own byte-pinned provenance row.
    """

    path = Path(prompts_csv).resolve()
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"invalid prompts CSV: {path}")
    source_index = {source.asset_id: source for source in sources}
    prompts: list[BoxPrompt] = []
    seen_ids: set[str] = set()
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _strict_header(
            reader.fieldnames,
            required=PROMPT_FIELDS,
            location=path,
            exact=True,
        )
        for line, row in enumerate(reader, start=2):
            location = f"{path}:{line}"
            asset_id = _required_text(row, "asset_id", location)
            if asset_id not in source_index:
                raise ValueError(f"{location}: unknown asset_id {asset_id!r}")
            if asset_id in seen_ids:
                raise ValueError(f"{location}: duplicate prompt for {asset_id!r}")
            seen_ids.add(asset_id)
            source = source_index[asset_id]
            if source.mime_type == "image/svg+xml":
                raise ValueError(
                    f"{location}: SVG sources require a separately pinned raster "
                    "derivative before SAM2 segmentation"
                )
            try:
                box = tuple(
                    float(_required_text(row, field, location))
                    for field in PROMPT_FIELDS[1:]
                )
            except ValueError as exc:
                raise ValueError(f"{location}: bbox values must be numeric") from exc
            if not all(math.isfinite(value) for value in box):
                raise ValueError(f"{location}: bbox values must be finite")
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= source.width and 0 <= y1 < y2 <= source.height):
                raise ValueError(
                    f"{location}: bbox is outside the {source.width}x{source.height} source"
                )
            prompts.append(BoxPrompt(asset_id=asset_id, bbox_xyxy=box))
    if not prompts:
        raise ValueError(f"{path}: at least one prompt row is required")
    return tuple(prompts)


def _strict_lowercase_bool(row: dict[str, str], field: str, location: str) -> bool:
    value = _required_text(row, field, location)
    if value not in {"true", "false"}:
        raise ValueError(f"{location}: {field} must be lowercase true or false")
    return value == "true"


def load_verified_review_ledger(
    reviews_csv: Path | str,
    *,
    manifest_csv: Path | str,
) -> tuple[HardNegativeReview, ...]:
    """Verify an external human ledger against an unmodified staging manifest.

    The ledger is a decision record only. It cannot promote a mask into an
    evaluation corpus or memory bank; those authorizations must remain false
    here, while the generated manifest must still describe pending,
    non-evaluation, non-bank staging rows.
    """

    reviews_path = Path(reviews_csv).resolve()
    manifest_path = Path(manifest_csv).resolve()
    for role, path in (("review ledger", reviews_path), ("manifest", manifest_path)):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"invalid {role} CSV: {path}")

    manifest_required = (
        "segmentation_id",
        "asset_id",
        "mask_sha256",
        "review_status",
        "evaluation_role",
        "bank_inclusion_authorized",
    )
    manifest_bindings: dict[str, tuple[str, str]] = {}
    manifest_order: list[str] = []
    manifest_asset_ids: set[str] = set()
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _strict_header(
            reader.fieldnames,
            required=manifest_required,
            location=manifest_path,
            exact=False,
        )
        for line, row in enumerate(reader, start=2):
            location = f"{manifest_path}:{line}"
            if None in row:
                raise ValueError(f"{location}: row has values beyond the CSV header")
            segmentation_id = _required_text(row, "segmentation_id", location)
            asset_id = _required_text(row, "asset_id", location)
            mask_sha256 = _required_text(row, "mask_sha256", location)
            if segmentation_id in manifest_bindings:
                raise ValueError(
                    f"{location}: duplicate manifest segmentation_id {segmentation_id!r}"
                )
            if asset_id in manifest_asset_ids:
                raise ValueError(f"{location}: duplicate manifest asset_id {asset_id!r}")
            if _SHA256.fullmatch(mask_sha256) is None:
                raise ValueError(f"{location}: invalid manifest mask SHA-256")
            if _required_text(row, "review_status", location) != "pending_visual_review":
                raise ValueError(
                    f"{location}: generated manifest review_status must remain pending"
                )
            if _required_text(row, "evaluation_role", location) != "not_evaluation":
                raise ValueError(
                    f"{location}: generated manifest must remain outside evaluation"
                )
            if _strict_lowercase_bool(
                row, "bank_inclusion_authorized", location
            ):
                raise ValueError(
                    f"{location}: generated manifest cannot authorize bank inclusion"
                )
            manifest_bindings[segmentation_id] = (asset_id, mask_sha256)
            manifest_order.append(segmentation_id)
            manifest_asset_ids.add(asset_id)
    if not manifest_order:
        raise ValueError(f"{manifest_path}: manifest has no rows")

    reviews: dict[str, HardNegativeReview] = {}
    with reviews_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _strict_header(
            reader.fieldnames,
            required=REVIEW_LEDGER_FIELDS,
            location=reviews_path,
            exact=True,
        )
        for line, row in enumerate(reader, start=2):
            location = f"{reviews_path}:{line}"
            if None in row:
                raise ValueError(f"{location}: row has values beyond the CSV header")
            segmentation_id = _required_text(row, "segmentation_id", location)
            if segmentation_id in reviews:
                raise ValueError(
                    f"{location}: duplicate review for {segmentation_id!r}"
                )
            if segmentation_id not in manifest_bindings:
                raise ValueError(
                    f"{location}: unknown manifest segmentation_id {segmentation_id!r}"
                )
            asset_id = _required_text(row, "asset_id", location)
            mask_sha256 = _required_text(row, "mask_sha256", location)
            expected_asset, expected_mask_sha256 = manifest_bindings[segmentation_id]
            if asset_id != expected_asset:
                raise ValueError(f"{location}: asset_id does not match manifest")
            if mask_sha256 != expected_mask_sha256:
                raise ValueError(f"{location}: mask_sha256 does not match manifest")
            if _SHA256.fullmatch(mask_sha256) is None:
                raise ValueError(f"{location}: invalid mask SHA-256")

            status = _required_text(row, "review_status", location)
            if status not in REVIEW_STATUSES:
                raise ValueError(f"{location}: unsupported review_status {status!r}")
            clean_full_planform = _strict_lowercase_bool(
                row, "clean_full_planform", location
            )
            if clean_full_planform and status != "visual_pass":
                raise ValueError(
                    f"{location}: only visual_pass may set clean_full_planform=true"
                )
            evaluation_authorized = _strict_lowercase_bool(
                row, "evaluation_inclusion_authorized", location
            )
            bank_authorized = _strict_lowercase_bool(
                row, "bank_inclusion_authorized", location
            )
            if evaluation_authorized or bank_authorized:
                raise ValueError(
                    f"{location}: review ledger cannot authorize evaluation or bank inclusion"
                )
            reviews[segmentation_id] = HardNegativeReview(
                segmentation_id=segmentation_id,
                asset_id=asset_id,
                mask_sha256=mask_sha256,
                review_status=status,
                clean_full_planform=clean_full_planform,
                diagnostic_role=_required_text(row, "diagnostic_role", location),
                review_notes=_required_text(row, "review_notes", location),
                evaluation_inclusion_authorized=evaluation_authorized,
                bank_inclusion_authorized=bank_authorized,
            )

    missing = set(manifest_bindings) - set(reviews)
    if missing:
        raise ValueError(
            f"{reviews_path}: exactly one review is required for every manifest row; "
            f"missing={sorted(missing)}"
        )
    return tuple(reviews[segmentation_id] for segmentation_id in manifest_order)


def assert_review_staging_output(
    output: Path | str,
    *,
    repository_root: Path | str,
) -> Path:
    """Require this tool's output to remain inside open-asset staging."""

    out = Path(output).resolve()
    repo = Path(repository_root).resolve()
    staging = (repo / "data" / "open_assets" / "staging").resolve()
    try:
        out.relative_to(staging)
    except ValueError as exc:
        raise RuntimeError(
            f"review-only hard-negative output must be under {staging}"
        ) from exc
    for forbidden in (repo / "data" / "bank_sources", repo / "data" / "evaluation"):
        try:
            out.relative_to(forbidden.resolve())
        except ValueError:
            continue
        raise RuntimeError(f"refusing review output under protected path {forbidden}")
    return out


__all__ = [
    "PROVENANCE_SCHEMA_VERSION",
    "PROMPT_FIELDS",
    "REVIEW_LEDGER_FIELDS",
    "REVIEW_STATUSES",
    "BoxPrompt",
    "HardNegativeSource",
    "HardNegativeReview",
    "assert_review_staging_output",
    "load_box_prompts",
    "load_verified_review_ledger",
    "load_verified_sources",
    "sha256_file",
]
