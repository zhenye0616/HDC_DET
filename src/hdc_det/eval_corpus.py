"""Provenance-bound ingestion and freezing for evaluation mask corpora.

This module implements the deliberately small first production slice:

* validate immutable source assets and their leakage groups;
* ingest reviewed or pending full-frame manual negative masks into staging;
* apply a complete clip policy and freeze one or more input corpora;
* verify every source, manifest, policy, and mask hash in a freeze.

Frozen corpora retain the columns consumed by :mod:`tools.eval_bank` while
adding enough provenance to audit where every negative came from.  No model or
bank score participates in deduplication or selection.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image

from hdc_det.mask_quality import analyze_mask


SCHEMA_VERSION = 1
SELECTION_ALGORITHM = "exact-mask-dedupe+even-source-group-v1"
VALID_DOMAINS = frozenset(("real", "synthetic"))
VALID_MEDIA_TYPES = frozenset(("image", "video"))
VALID_LABELS = frozenset(("pos", "confuser"))
VALID_SPLITS = frozenset(("train", "dev", "test"))
VALID_NEGATIVE_KINDS = frozenset(("object_confuser", "segmentation_junk"))
VALID_REVIEW_STATUSES = frozenset(("pending", "accepted", "rejected"))

SOURCE_FIELDS = (
    "source_id",
    "clip_id",
    "source_group",
    "asset_path",
    "asset_sha256",
    "domain",
    "media_type",
    "origin",
    "license",
    "collection_group",
)

CANDIDATE_FIELDS = (
    "sample_id",
    "mask_path",
    "mask_sha256",
    "source_registry_sha256",
    "source_id",
    "source_asset_sha256",
    "clip_id",
    "label",
    "domain",
    "group",
    "source_group",
    "collection_group",
    "suspect",
    "row",
    "frame",
    "area",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "negative_kind",
    "object_class",
    "junk_type",
    "mask_origin",
    "review_status",
    "reviewer_id",
    "reviewed_at",
)

POLICY_REQUIRED_FIELDS = (
    "clip_id",
    "include",
    "label",
    "split",
    "negative_kind",
    "object_class",
    "junk_type",
    "review_status",
    "reviewer_id",
    "reviewed_at",
)

FROZEN_MANIFEST_FIELDS = (
    "sample_id",
    "mask_path",
    "mask_sha256",
    "source_id",
    "source_asset_sha256",
    "clip_id",
    "label",
    "include",
    "split",
    "domain",
    "group",
    "source_group",
    "collection_group",
    "origin",
    "license",
    "suspect",
    "row",
    "frame",
    "area",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "negative_kind",
    "object_class",
    "junk_type",
    "mask_origin",
    "review_status",
    "reviewer_id",
    "reviewed_at",
    "review_reason",
    "input_manifest_sha256",
)

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")


class CorpusError(ValueError):
    """Raised when corpus provenance or content fails closed validation."""


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )


def _json_sha256(value: Any) -> str:
    return hashlib.sha256(_stable_json(value).encode("utf-8")).hexdigest()


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _safe_id(value: Any, field: str) -> str:
    value = _text(value)
    if not _SAFE_ID.fullmatch(value):
        raise CorpusError(
            f"{field} must match {_SAFE_ID.pattern!r}, got {value!r}"
        )
    return value


def _parse_bool(value: Any, *, field: str) -> bool:
    normalized = _text(value).lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise CorpusError(f"{field} must be true/false, got {value!r}")


def _parse_nonnegative_int(value: Any, *, field: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise CorpusError(f"{field} must be an integer, got {value!r}") from exc
    if parsed < 0:
        raise CorpusError(f"{field} must be nonnegative, got {parsed}")
    return parsed


def _validate_iso8601(value: str, *, field: str) -> str:
    value = _text(value)
    if not value:
        raise CorpusError(f"{field} is required")
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise CorpusError(f"{field} must be ISO-8601, got {value!r}") from exc
    return value


def _parse_csv_bytes(
    data: bytes, path: Path
) -> tuple[list[str], list[dict[str, str]]]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CorpusError(f"CSV is not UTF-8: {path}") from exc
    reader = csv.DictReader(io.StringIO(text, newline=""))
    fields = list(reader.fieldnames or [])
    rows = [dict(row) for row in reader]
    if not fields:
        raise CorpusError(f"CSV has no header: {path}")
    return fields, rows


def _read_csv_bound(
    path: Path,
) -> tuple[list[str], list[dict[str, str]], str, bytes]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CorpusError(f"cannot read CSV {path}: {exc}") from exc
    fields, rows = _parse_csv_bytes(data, path)
    return fields, rows, hashlib.sha256(data).hexdigest(), data


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    fields, rows, _digest, _data = _read_csv_bound(path)
    return fields, rows


def _atomic_write_csv(
    path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=fieldnames, extrasaction="ignore"
            )
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in fieldnames})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _resolve_under(root: Path, relative: str, *, field: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute():
        raise CorpusError(f"{field} must be relative to its corpus root")
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise CorpusError(f"{field} escapes corpus root: {relative!r}") from exc
    return resolved


def _normalize_origin(row: Mapping[str, Any]) -> str:
    return _text(row.get("origin", row.get("origin_url")))


def _normalize_collection(row: Mapping[str, Any]) -> str:
    return _text(row.get("collection_group", row.get("collection")))


def validate_source_registry(
    path: str | os.PathLike[str],
    *,
    _bound_bytes: bytes | None = None,
) -> list[dict[str, str]]:
    """Validate and normalize a source registry.

    Asset paths are resolved relative to the registry and emitted as absolute
    paths.  ``source_id`` and ``clip_id`` are unique.  ``source_group`` may
    intentionally repeat for related clips/assets and is the split/leakage
    unit; broader related collections use ``collection_group``.
    """

    registry_path = Path(path).resolve()
    if _bound_bytes is None:
        fields, rows = _read_csv(registry_path)
    else:
        fields, rows = _parse_csv_bytes(_bound_bytes, registry_path)
    required = {
        "source_id",
        "clip_id",
        "source_group",
        "asset_path",
        "asset_sha256",
        "domain",
        "media_type",
        "license",
    }
    missing = required - set(fields)
    if "origin" not in fields and "origin_url" not in fields:
        missing.add("origin")
    if "collection_group" not in fields and "collection" not in fields:
        missing.add("collection_group")
    if missing:
        raise CorpusError(
            "source registry missing columns: " + ", ".join(sorted(missing))
        )
    if not rows:
        raise CorpusError("source registry is empty")

    seen: dict[str, set[str]] = {"source_id": set(), "clip_id": set()}
    normalized: list[dict[str, str]] = []
    for line_no, row in enumerate(rows, start=2):
        source_id = _safe_id(row.get("source_id"), "source_id")
        clip_id = _safe_id(row.get("clip_id"), "clip_id")
        source_group = _safe_id(row.get("source_group"), "source_group")
        for key, value in (("source_id", source_id), ("clip_id", clip_id)):
            if value in seen[key]:
                raise CorpusError(
                    f"duplicate {key} {value!r} at registry line {line_no}"
                )
            seen[key].add(value)

        raw_asset = _text(row.get("asset_path"))
        if not raw_asset:
            raise CorpusError(f"asset_path is required at registry line {line_no}")
        asset = Path(raw_asset)
        if not asset.is_absolute():
            asset = registry_path.parent / asset
        asset = asset.resolve()
        if not asset.is_file():
            raise CorpusError(f"source asset does not exist: {asset}")
        expected_hash = _text(row.get("asset_sha256")).lower()
        if not _HEX64.fullmatch(expected_hash):
            raise CorpusError(
                f"invalid asset_sha256 for source {source_id!r}: {expected_hash!r}"
            )
        actual_hash = sha256_file(asset)
        if expected_hash != actual_hash:
            raise CorpusError(
                f"asset_sha256 mismatch for source {source_id!r}: "
                f"registry={expected_hash}, actual={actual_hash}"
            )

        domain = _text(row.get("domain")).lower()
        if domain not in VALID_DOMAINS:
            raise CorpusError(
                f"invalid domain {domain!r} for source {source_id!r}"
            )
        media_type = _text(row.get("media_type")).lower()
        if media_type not in VALID_MEDIA_TYPES:
            raise CorpusError(
                f"invalid media_type {media_type!r} for source {source_id!r}"
            )
        origin = _normalize_origin(row)
        license_name = _text(row.get("license"))
        collection = _normalize_collection(row)
        for key, value in (
            ("origin", origin),
            ("license", license_name),
            ("collection_group", collection),
        ):
            if not value:
                raise CorpusError(
                    f"{key} is required for source {source_id!r}"
                )

        normalized.append(
            {
                "source_id": source_id,
                "clip_id": clip_id,
                "source_group": source_group,
                "asset_path": str(asset),
                "asset_sha256": actual_hash,
                "domain": domain,
                "media_type": media_type,
                "origin": origin,
                "license": license_name,
                "collection_group": collection,
            }
        )
    return sorted(normalized, key=lambda row: row["source_id"])


def _source_media_info(source: Mapping[str, str]) -> tuple[int, int, int]:
    asset = source["asset_path"]
    if source["media_type"] == "image":
        try:
            with Image.open(asset) as image:
                return int(image.width), int(image.height), 1
        except OSError as exc:
            raise CorpusError(f"cannot read source image {asset}: {exc}") from exc

    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - project dependency exists.
        raise CorpusError("opencv is required to inspect video dimensions") from exc
    capture = cv2.VideoCapture(asset)
    try:
        if not capture.isOpened():
            raise CorpusError(f"cannot open source video: {asset}")
        width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    finally:
        capture.release()
    if width <= 0 or height <= 0 or frame_count <= 0:
        raise CorpusError(f"source video has invalid dimensions/frame count: {asset}")
    return width, height, frame_count


def _load_binary_mask(
    path: str | os.PathLike[str], *, require_nonempty: bool = True
) -> np.ndarray:
    try:
        with Image.open(path) as image:
            array = np.asarray(image)
    except OSError as exc:
        raise CorpusError(f"cannot read mask {path}: {exc}") from exc
    if array.ndim != 2:
        raise CorpusError(f"mask must be a single-channel 2-D image: {path}")
    values = set(np.unique(array).tolist())
    if not values.issubset({False, True, 0, 1, 255}):
        raise CorpusError(
            f"mask must be binary (0/1 or 0/255), found {sorted(values)[:10]}"
        )
    binary = array != 0
    if require_nonempty and not np.any(binary):
        raise CorpusError("mask must be nonempty")
    return binary


def _write_binary_png_atomic(mask: np.ndarray, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.stem}.", suffix=".png", dir=destination.parent
    )
    os.close(fd)
    try:
        image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L").convert("1")
        image.save(temporary, format="PNG")
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _validate_negative_fields(
    negative_kind: str, object_class: str, junk_type: str
) -> tuple[str, str, str]:
    negative_kind = _text(negative_kind).lower()
    object_class = _text(object_class)
    junk_type = _text(junk_type)
    if negative_kind not in VALID_NEGATIVE_KINDS:
        raise CorpusError(
            f"negative_kind must be one of {sorted(VALID_NEGATIVE_KINDS)}"
        )
    if negative_kind == "object_confuser":
        if not object_class or junk_type:
            raise CorpusError(
                "object_confuser requires object_class and forbids junk_type"
            )
    else:
        if not junk_type or object_class:
            raise CorpusError(
                "segmentation_junk requires junk_type and forbids object_class"
            )
    return negative_kind, object_class, junk_type


def _candidate_id(payload: Mapping[str, Any]) -> str:
    return "sample_" + _json_sha256(payload)[:24]


def ingest_manual_mask(
    source_registry: str | os.PathLike[str],
    candidate_root: str | os.PathLike[str],
    *,
    source_id: str,
    mask_path: str | os.PathLike[str],
    negative_kind: str,
    object_class: str = "",
    junk_type: str = "",
    frame: int = 0,
    row: int | None = None,
    sample_id: str | None = None,
    suspect: bool = False,
    review_status: str = "pending",
    reviewer_id: str = "",
    reviewed_at: str = "",
) -> dict[str, Any]:
    """Ingest one full-frame manual negative mask into mutable staging."""

    registry_path = Path(source_registry).resolve()
    try:
        registry_bytes = registry_path.read_bytes()
    except OSError as exc:
        raise CorpusError(f"cannot read source registry {registry_path}: {exc}") from exc
    registry_digest = hashlib.sha256(registry_bytes).hexdigest()
    sources = validate_source_registry(registry_path, _bound_bytes=registry_bytes)
    by_id = {source["source_id"]: source for source in sources}
    source_id = _safe_id(source_id, "source_id")
    if source_id not in by_id:
        raise CorpusError(f"unknown source_id {source_id!r}")
    source = by_id[source_id]
    frame = _parse_nonnegative_int(frame, field="frame")
    if source["media_type"] == "image" and frame != 0:
        raise CorpusError("image sources only support frame=0")
    row = frame if row is None else _parse_nonnegative_int(row, field="row")
    negative_kind, object_class, junk_type = _validate_negative_fields(
        negative_kind, object_class, junk_type
    )
    review_status = _text(review_status).lower()
    if review_status not in VALID_REVIEW_STATUSES:
        raise CorpusError(
            f"invalid review_status {review_status!r}; "
            f"expected {sorted(VALID_REVIEW_STATUSES)}"
        )
    reviewer_id = _text(reviewer_id)
    reviewed_at = _text(reviewed_at)
    if review_status == "accepted":
        if not reviewer_id:
            raise CorpusError("accepted review requires reviewer_id")
        _validate_iso8601(reviewed_at, field="reviewed_at")

    mask = _load_binary_mask(mask_path)
    expected_width, expected_height, source_frame_count = _source_media_info(source)
    if source["media_type"] == "video" and frame >= source_frame_count:
        raise CorpusError(
            f"frame {frame} is outside source video range "
            f"0..{source_frame_count - 1}"
        )
    if mask.shape != (expected_height, expected_width):
        raise CorpusError(
            "manual mask must be full-frame: "
            f"mask={mask.shape[1]}x{mask.shape[0]}, "
            f"source={expected_width}x{expected_height}"
        )
    quality = analyze_mask(mask)

    identity_payload = {
        "source_id": source_id,
        "source_asset_sha256": source["asset_sha256"],
        "frame": frame,
        "input_mask_sha256": sha256_file(mask_path),
        "negative_kind": negative_kind,
        "object_class": object_class,
        "junk_type": junk_type,
    }
    final_sample_id = (
        _safe_id(sample_id, "sample_id")
        if sample_id is not None
        else _candidate_id(identity_payload)
    )
    candidate = Path(candidate_root).resolve()
    manifest_path = candidate / "manifest.csv"
    existing: list[dict[str, str]] = []
    if manifest_path.exists():
        fields, existing = _read_csv(manifest_path)
        missing = set(CANDIDATE_FIELDS) - set(fields)
        if missing:
            raise CorpusError(
                "candidate manifest missing columns: "
                + ", ".join(sorted(missing))
            )
    if any(row_["sample_id"] == final_sample_id for row_ in existing):
        raise CorpusError(f"duplicate sample_id {final_sample_id!r}")

    relative_mask = Path("masks") / source["clip_id"] / f"{final_sample_id}.png"
    destination = candidate / relative_mask
    if destination.exists():
        raise CorpusError(f"candidate mask already exists: {destination}")
    _write_binary_png_atomic(mask, destination)
    output_hash = sha256_file(destination)

    record: dict[str, Any] = {
        "sample_id": final_sample_id,
        "mask_path": relative_mask.as_posix(),
        "mask_sha256": output_hash,
        "source_registry_sha256": registry_digest,
        "source_id": source_id,
        "source_asset_sha256": source["asset_sha256"],
        "clip_id": source["clip_id"],
        "label": "confuser",
        "domain": source["domain"],
        "group": source["source_group"],
        "source_group": source["source_group"],
        "collection_group": source["collection_group"],
        "suspect": int(bool(suspect)),
        "row": row,
        "frame": frame,
        "area": quality["area"],
        "bbox_x": quality["bbox_x"],
        "bbox_y": quality["bbox_y"],
        "bbox_w": quality["bbox_w"],
        "bbox_h": quality["bbox_h"],
        "negative_kind": negative_kind,
        "object_class": object_class,
        "junk_type": junk_type,
        "mask_origin": "manual",
        "review_status": review_status,
        "reviewer_id": reviewer_id,
        "reviewed_at": reviewed_at,
    }
    try:
        combined = existing + [{key: _text(value) for key, value in record.items()}]
        combined.sort(key=lambda item: item["sample_id"])
        _atomic_write_csv(manifest_path, CANDIDATE_FIELDS, combined)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return record


def _load_clip_policy(
    path: str | os.PathLike[str], expected_clips: set[str]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], str]:
    policy_path = Path(path).resolve()
    fields, raw_rows, policy_digest, _policy_bytes = _read_csv_bound(policy_path)
    missing = set(POLICY_REQUIRED_FIELDS) - set(fields)
    if missing:
        raise CorpusError(
            "clip policy missing columns: " + ", ".join(sorted(missing))
        )
    policies: dict[str, dict[str, Any]] = {}
    normalized_rows: list[dict[str, Any]] = []
    for line_no, row in enumerate(raw_rows, start=2):
        clip_id = _safe_id(row.get("clip_id"), "clip_id")
        if clip_id in policies:
            raise CorpusError(f"duplicate clip policy for {clip_id!r}")
        include = _parse_bool(row.get("include"), field="include")
        normalized: dict[str, Any] = {
            "clip_id": clip_id,
            "include": include,
            "label": _text(row.get("label")).lower(),
            "split": _text(row.get("split")).lower(),
            "negative_kind": _text(row.get("negative_kind")).lower(),
            "object_class": _text(row.get("object_class")),
            "junk_type": _text(row.get("junk_type")),
            "review_status": _text(row.get("review_status")).lower(),
            "reviewer_id": _text(row.get("reviewer_id")),
            "reviewed_at": _text(row.get("reviewed_at")),
            "reason": _text(row.get("reason")),
            "suspect": (
                _parse_bool(row.get("suspect"), field="suspect")
                if _text(row.get("suspect"))
                else False
            ),
        }
        if include:
            if normalized["label"] not in VALID_LABELS:
                raise CorpusError(
                    f"included clip {clip_id!r} has invalid label"
                )
            if normalized["split"] not in VALID_SPLITS:
                raise CorpusError(
                    f"included clip {clip_id!r} has invalid split"
                )
            if normalized["review_status"] != "accepted":
                raise CorpusError(
                    f"included clip {clip_id!r} must have accepted review"
                )
            if not normalized["reviewer_id"]:
                raise CorpusError(
                    f"included clip {clip_id!r} requires reviewer_id"
                )
            _validate_iso8601(
                normalized["reviewed_at"], field=f"{clip_id}.reviewed_at"
            )
            if normalized["label"] == "confuser":
                (
                    normalized["negative_kind"],
                    normalized["object_class"],
                    normalized["junk_type"],
                ) = _validate_negative_fields(
                    normalized["negative_kind"],
                    normalized["object_class"],
                    normalized["junk_type"],
                )
            elif any(
                normalized[key]
                for key in ("negative_kind", "object_class", "junk_type")
            ):
                raise CorpusError(
                    f"positive clip {clip_id!r} must not have negative subtype fields"
                )
        policies[clip_id] = normalized
        normalized_rows.append(normalized)

    actual_clips = set(policies)
    if actual_clips != expected_clips:
        missing_clips = sorted(expected_clips - actual_clips)
        extra_clips = sorted(actual_clips - expected_clips)
        raise CorpusError(
            "clip policy must cover input clips exactly: "
            f"missing={missing_clips}, extra={extra_clips}"
        )
    return (
        sorted(normalized_rows, key=lambda row: row["clip_id"]),
        policies,
        policy_digest,
    )


def _corpus_manifest(corpus: str | os.PathLike[str]) -> tuple[Path, Path]:
    path = Path(corpus).resolve()
    if path.is_dir():
        return path, path / "manifest.csv"
    if path.is_file():
        return path.parent, path
    raise CorpusError(f"input corpus does not exist: {path}")


def _load_input_rows(
    corpora: Sequence[str | os.PathLike[str]],
    sources_by_clip: Mapping[str, Mapping[str, str]],
    source_registry_sha256: str,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    if not corpora:
        raise CorpusError("at least one input corpus is required")
    seen_manifests: set[Path] = set()
    seen_sample_ids: dict[str, tuple[Path, int]] = {}
    loaded: list[dict[str, Any]] = []
    artifacts: list[dict[str, str]] = []
    for corpus in corpora:
        root, manifest = _corpus_manifest(corpus)
        if manifest in seen_manifests:
            raise CorpusError(f"duplicate input corpus manifest: {manifest}")
        seen_manifests.add(manifest)
        fields, rows, manifest_hash, _manifest_bytes = _read_csv_bound(manifest)
        missing = {"mask_path", "clip_id"} - set(fields)
        if missing:
            raise CorpusError(
                f"input manifest {manifest} missing columns {sorted(missing)}"
            )
        modern_markers = {
            "sample_id",
            "source_id",
            "source_asset_sha256",
            "source_registry_sha256",
        }
        modern_manifest = bool(modern_markers & set(fields))
        if modern_manifest:
            required_modern = {
                "source_id",
                "source_asset_sha256",
                "source_registry_sha256",
            }
            missing_modern = required_modern - set(fields)
            if missing_modern:
                raise CorpusError(
                    f"modern input manifest {manifest} missing provenance columns "
                    f"{sorted(missing_modern)}"
                )
        artifacts.append({"path": str(manifest), "sha256": manifest_hash})
        for ordinal, row in enumerate(rows):
            clip_id = _safe_id(row.get("clip_id"), "clip_id")
            if clip_id not in sources_by_clip:
                raise CorpusError(
                    f"input clip {clip_id!r} has no source registry link"
                )
            source = sources_by_clip[clip_id]
            row_source = _text(row.get("source_id"))
            if modern_manifest and not row_source:
                raise CorpusError(
                    f"modern row for clip {clip_id!r} has blank source_id"
                )
            if row_source and row_source != source["source_id"]:
                raise CorpusError(
                    f"source_id mismatch for clip {clip_id!r}: "
                    f"row={row_source!r}, registry={source['source_id']!r}"
                )
            row_asset_hash = _text(row.get("source_asset_sha256")).lower()
            if modern_manifest and not _HEX64.fullmatch(row_asset_hash):
                raise CorpusError(
                    f"modern row for clip {clip_id!r} has invalid/blank "
                    "source_asset_sha256"
                )
            if row_asset_hash and row_asset_hash != source["asset_sha256"]:
                raise CorpusError(
                    f"source_asset_sha256 mismatch for clip {clip_id!r}: "
                    f"row={row_asset_hash!r}, registry={source['asset_sha256']!r}"
                )
            row_registry_hash = _text(row.get("source_registry_sha256")).lower()
            if modern_manifest and not _HEX64.fullmatch(row_registry_hash):
                raise CorpusError(
                    f"modern row for clip {clip_id!r} has invalid/blank "
                    "source_registry_sha256"
                )
            if row_registry_hash and row_registry_hash != source_registry_sha256:
                raise CorpusError(
                    f"source_registry_sha256 mismatch for clip {clip_id!r}: "
                    f"row={row_registry_hash!r}, current={source_registry_sha256!r}"
                )
            row_group = _text(row.get("source_group", row.get("group")))
            if row_group and row_group != source["source_group"]:
                raise CorpusError(
                    f"source_group mismatch for clip {clip_id!r}: "
                    f"row={row_group!r}, registry={source['source_group']!r}"
                )
            row_domain = _text(row.get("domain")).lower()
            if row_domain and row_domain != source["domain"]:
                raise CorpusError(f"domain mismatch for clip {clip_id!r}")

            relative_mask = _text(row.get("mask_path"))
            mask_file = _resolve_under(root, relative_mask, field="mask_path")
            if not mask_file.is_file():
                raise CorpusError(f"missing input mask: {mask_file}")
            actual_hash = sha256_file(mask_file)
            declared_hash = _text(row.get("mask_sha256")).lower()
            if declared_hash and declared_hash != actual_hash:
                raise CorpusError(
                    f"mask_sha256 mismatch in {manifest} for {relative_mask}"
                )
            mask = _load_binary_mask(mask_file)
            quality = analyze_mask(mask)
            frame = _parse_nonnegative_int(
                row.get("frame", ordinal), field="frame"
            )
            row_number = _parse_nonnegative_int(
                row.get("row", ordinal), field="row"
            )
            sample_id = _text(row.get("sample_id"))
            if sample_id:
                sample_id = _safe_id(sample_id, "sample_id")
            else:
                sample_id = _candidate_id(
                    {
                        "source_id": source["source_id"],
                        "clip_id": clip_id,
                        "frame": frame,
                        "row": row_number,
                        "mask_sha256": actual_hash,
                    }
                )
            if sample_id in seen_sample_ids:
                prior_manifest, prior_line = seen_sample_ids[sample_id]
                raise CorpusError(
                    f"duplicate sample_id {sample_id!r} across input corpora: "
                    f"{prior_manifest}:{prior_line} and {manifest}:{ordinal + 2}"
                )
            seen_sample_ids[sample_id] = (manifest, ordinal + 2)
            loaded.append(
                {
                    "sample_id": sample_id,
                    "_input_mask": str(mask_file),
                    "_input_manifest_sha256": manifest_hash,
                    "_input_ordinal": ordinal,
                    "mask_sha256": actual_hash,
                    "source_id": source["source_id"],
                    "source_asset_sha256": source["asset_sha256"],
                    "clip_id": clip_id,
                    "domain": source["domain"],
                    "source_group": source["source_group"],
                    "collection_group": source["collection_group"],
                    "origin": source["origin"],
                    "license": source["license"],
                    "suspect": _parse_bool(
                        row.get("suspect", "0"), field="suspect"
                    ),
                    "row": row_number,
                    "frame": frame,
                    "area": quality["area"],
                    "bbox_x": quality["bbox_x"],
                    "bbox_y": quality["bbox_y"],
                    "bbox_w": quality["bbox_w"],
                    "bbox_h": quality["bbox_h"],
                    "mask_origin": _text(row.get("mask_origin")) or "imported_base",
                }
            )
    return loaded, artifacts


def _stable_row_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row["source_group"],
        row["clip_id"],
        int(row["frame"]),
        int(row["row"]),
        row["sample_id"],
        row["_input_manifest_sha256"],
        int(row["_input_ordinal"]),
    )


def _evenly_select(rows: Sequence[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=_stable_row_key)
    if len(ordered) <= cap:
        return ordered
    if cap == 1:
        return [ordered[(len(ordered) - 1) // 2]]
    indices = [i * (len(ordered) - 1) // (cap - 1) for i in range(cap)]
    return [ordered[index] for index in indices]


def _mask_set_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: item["mask_path"]):
        digest.update(row["mask_path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(row["mask_sha256"]))
    return digest.hexdigest()


def _frozen_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "source_ids": len({row["source_id"] for row in rows}),
        "source_groups": len({row["source_group"] for row in rows}),
        "clips": len({row["clip_id"] for row in rows}),
        "labels": dict(sorted(Counter(row["label"] for row in rows).items())),
        "splits": dict(sorted(Counter(row["split"] for row in rows).items())),
        "negative_kinds": dict(
            sorted(
                Counter(
                    row["negative_kind"] or "not_applicable" for row in rows
                ).items()
            )
        ),
    }


def freeze_corpora(
    source_registry: str | os.PathLike[str],
    corpora: Sequence[str | os.PathLike[str]],
    clip_policy: str | os.PathLike[str],
    output: str | os.PathLike[str],
    *,
    freeze_id: str,
    max_per_source_group: int,
) -> dict[str, Any]:
    """Freeze one or more candidate/base corpora into an immutable tree."""

    freeze_id = _safe_id(freeze_id, "freeze_id")
    if max_per_source_group < 1:
        raise CorpusError("max_per_source_group must be at least 1")
    output_path = Path(output).resolve()
    if output_path.exists():
        raise CorpusError(f"refusing to overwrite frozen corpus: {output_path}")

    registry_path = Path(source_registry).resolve()
    try:
        registry_bytes = registry_path.read_bytes()
    except OSError as exc:
        raise CorpusError(f"cannot read source registry {registry_path}: {exc}") from exc
    registry_hash = hashlib.sha256(registry_bytes).hexdigest()
    sources = validate_source_registry(registry_path, _bound_bytes=registry_bytes)
    sources_by_clip = {source["clip_id"]: source for source in sources}
    input_rows, input_artifacts = _load_input_rows(
        corpora, sources_by_clip, registry_hash
    )
    expected_clips = {row["clip_id"] for row in input_rows}
    policy_rows, policy_by_clip, clip_policy_digest = _load_clip_policy(
        clip_policy, expected_clips
    )

    included: list[dict[str, Any]] = []
    excluded_count = 0
    for row in input_rows:
        policy = policy_by_clip[row["clip_id"]]
        if not policy["include"]:
            excluded_count += 1
            continue
        final = dict(row)
        final.update(
            {
                "label": policy["label"],
                "include": 1,
                "split": policy["split"],
                "negative_kind": policy["negative_kind"],
                "object_class": policy["object_class"],
                "junk_type": policy["junk_type"],
                "review_status": policy["review_status"],
                "reviewer_id": policy["reviewer_id"],
                "reviewed_at": policy["reviewed_at"],
                "review_reason": policy["reason"],
                "suspect": int(bool(policy["suspect"] or row["suspect"])),
            }
        )
        included.append(final)

    group_splits: dict[str, set[str]] = defaultdict(set)
    for row in included:
        group_splits[row["source_group"]].add(row["split"])
    split_conflicts = {
        group: sorted(splits)
        for group, splits in group_splits.items()
        if len(splits) > 1
    }
    if split_conflicts:
        raise CorpusError(
            "source_group cannot span splits: "
            + ", ".join(
                f"{group}={splits}"
                for group, splits in sorted(split_conflicts.items())
            )
        )

    included.sort(key=_stable_row_key)
    deduped: list[dict[str, Any]] = []
    seen_exact: set[tuple[str, str]] = set()
    duplicate_count = 0
    for row in included:
        key = (row["source_group"], row["mask_sha256"])
        if key in seen_exact:
            duplicate_count += 1
            continue
        seen_exact.add(key)
        deduped.append(row)

    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in deduped:
        by_group[row["source_group"]].append(row)
    selected: list[dict[str, Any]] = []
    for source_group in sorted(by_group):
        selected.extend(
            _evenly_select(by_group[source_group], max_per_source_group)
        )
    selected.sort(key=_stable_row_key)
    capped_count = len(deduped) - len(selected)
    if not selected:
        raise CorpusError("clip policy and selection leave an empty freeze")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{output_path.name}.tmp-", dir=output_path.parent
        )
    )
    try:
        final_rows: list[dict[str, Any]] = []
        used_destinations: set[str] = set()
        for row in selected:
            relative = (
                Path("masks")
                / row["source_group"]
                / f"{row['sample_id']}.png"
            ).as_posix()
            if relative in used_destinations:
                raise CorpusError(f"frozen mask path collision: {relative}")
            used_destinations.add(relative)
            destination = temporary / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(row["_input_mask"], destination)
            if sha256_file(destination) != row["mask_sha256"]:
                raise CorpusError(f"mask changed while copying: {row['_input_mask']}")
            final_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "mask_path": relative,
                    "mask_sha256": row["mask_sha256"],
                    "source_id": row["source_id"],
                    "source_asset_sha256": row["source_asset_sha256"],
                    "clip_id": row["clip_id"],
                    "label": row["label"],
                    "include": 1,
                    "split": row["split"],
                    "domain": row["domain"],
                    "group": row["source_group"],
                    "source_group": row["source_group"],
                    "collection_group": row["collection_group"],
                    "origin": row["origin"],
                    "license": row["license"],
                    "suspect": row["suspect"],
                    "row": row["row"],
                    "frame": row["frame"],
                    "area": row["area"],
                    "bbox_x": row["bbox_x"],
                    "bbox_y": row["bbox_y"],
                    "bbox_w": row["bbox_w"],
                    "bbox_h": row["bbox_h"],
                    "negative_kind": row["negative_kind"],
                    "object_class": row["object_class"],
                    "junk_type": row["junk_type"],
                    "mask_origin": row["mask_origin"],
                    "review_status": row["review_status"],
                    "reviewer_id": row["reviewer_id"],
                    "reviewed_at": row["reviewed_at"],
                    "review_reason": row["review_reason"],
                    "input_manifest_sha256": row["_input_manifest_sha256"],
                }
            )

        used_source_ids = {row["source_id"] for row in final_rows}
        frozen_sources = [
            source for source in sources if source["source_id"] in used_source_ids
        ]
        _atomic_write_csv(temporary / "sources.csv", SOURCE_FIELDS, frozen_sources)
        _atomic_write_csv(
            temporary / "manifest.csv", FROZEN_MANIFEST_FIELDS, final_rows
        )

        selection_policy = {
            "schema_version": SCHEMA_VERSION,
            "algorithm": SELECTION_ALGORITHM,
            "max_per_source_group": int(max_per_source_group),
            "source_registry": {
                "path": str(registry_path),
                "sha256": registry_hash,
            },
            "clip_policy": {
                "path": str(Path(clip_policy).resolve()),
                "sha256": clip_policy_digest,
                "rows": policy_rows,
            },
            "input_manifests": input_artifacts,
            "selection_counts": {
                "input_rows": len(input_rows),
                "policy_excluded_rows": excluded_count,
                "included_before_dedupe": len(included),
                "exact_duplicates_removed": duplicate_count,
                "rows_after_dedupe": len(deduped),
                "rows_removed_by_cap": capped_count,
                "frozen_rows": len(final_rows),
            },
        }
        _atomic_write_json(temporary / "selection_policy.json", selection_policy)

        counts = _frozen_counts(final_rows)
        freeze = {
            "schema_version": SCHEMA_VERSION,
            "freeze_id": freeze_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "selection_algorithm": SELECTION_ALGORITHM,
            "files": {
                "manifest.csv": sha256_file(temporary / "manifest.csv"),
                "sources.csv": sha256_file(temporary / "sources.csv"),
                "selection_policy.json": sha256_file(
                    temporary / "selection_policy.json"
                ),
            },
            "mask_set_sha256": _mask_set_sha256(final_rows),
            "counts": counts,
        }
        _atomic_write_json(temporary / "freeze.json", freeze)
        verify_frozen_corpus(temporary)
        os.replace(temporary, output_path)
        return freeze
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _load_frozen_manifest(
    path: Path, *, _bound_bytes: bytes | None = None
) -> list[dict[str, str]]:
    if _bound_bytes is None:
        fields, rows = _read_csv(path)
    else:
        fields, rows = _parse_csv_bytes(_bound_bytes, path)
    missing = set(FROZEN_MANIFEST_FIELDS) - set(fields)
    if missing:
        raise CorpusError(
            "frozen manifest missing columns: " + ", ".join(sorted(missing))
        )
    if not rows:
        raise CorpusError("frozen manifest is empty")
    return rows


def _validate_digest_reference(value: Any, *, field: str) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise CorpusError(f"{field} must be an artifact reference object")
    path = _text(value.get("path"))
    digest = _text(value.get("sha256")).lower()
    if not path:
        raise CorpusError(f"{field}.path is required")
    if not _HEX64.fullmatch(digest):
        raise CorpusError(f"{field}.sha256 must be a 64-character hex digest")
    return {"path": path, "sha256": digest}


def _load_and_validate_selection_policy(
    path: Path, *, _bound_bytes: bytes | None = None
) -> dict[str, Any]:
    try:
        data = path.read_bytes() if _bound_bytes is None else _bound_bytes
        policy = json.loads(data.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorpusError(f"cannot parse selection_policy.json: {exc}") from exc
    if not isinstance(policy, Mapping):
        raise CorpusError("selection_policy.json must contain an object")
    if policy.get("schema_version") != SCHEMA_VERSION:
        raise CorpusError("selection policy schema_version mismatch")
    if policy.get("algorithm") != SELECTION_ALGORITHM:
        raise CorpusError("selection policy algorithm mismatch")
    cap = policy.get("max_per_source_group")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise CorpusError("selection policy max_per_source_group must be positive")

    source_reference = _validate_digest_reference(
        policy.get("source_registry"), field="selection_policy.source_registry"
    )
    clip_policy = policy.get("clip_policy")
    clip_reference = _validate_digest_reference(
        clip_policy, field="selection_policy.clip_policy"
    )
    clip_rows = clip_policy.get("rows") if isinstance(clip_policy, Mapping) else None
    if not isinstance(clip_rows, list) or not all(
        isinstance(row, Mapping) for row in clip_rows
    ):
        raise CorpusError("selection_policy.clip_policy.rows must be a list of objects")
    clip_by_id: dict[str, dict[str, Any]] = {}
    for ordinal, raw_row in enumerate(clip_rows):
        clip_id = _safe_id(raw_row.get("clip_id"), "clip_id")
        if clip_id in clip_by_id:
            raise CorpusError(
                f"duplicate clip_id {clip_id!r} in selection policy rows"
            )
        row = dict(raw_row)
        try:
            row["include"] = _parse_bool(row.get("include"), field="include")
        except CorpusError as exc:
            raise CorpusError(
                f"invalid selection clip row {ordinal}: {exc}"
            ) from exc
        clip_by_id[clip_id] = row

    raw_inputs = policy.get("input_manifests")
    if not isinstance(raw_inputs, list) or not raw_inputs:
        raise CorpusError("selection_policy.input_manifests must be nonempty")
    input_references: list[dict[str, str]] = []
    seen_paths: set[str] = set()
    for ordinal, value in enumerate(raw_inputs):
        reference = _validate_digest_reference(
            value, field=f"selection_policy.input_manifests[{ordinal}]"
        )
        if reference["path"] in seen_paths:
            raise CorpusError("selection policy repeats an input manifest path")
        seen_paths.add(reference["path"])
        input_references.append(reference)

    counts = policy.get("selection_counts")
    if not isinstance(counts, Mapping):
        raise CorpusError("selection_policy.selection_counts must be an object")
    count_fields = (
        "input_rows",
        "policy_excluded_rows",
        "included_before_dedupe",
        "exact_duplicates_removed",
        "rows_after_dedupe",
        "rows_removed_by_cap",
        "frozen_rows",
    )
    normalized_counts: dict[str, int] = {}
    for field in count_fields:
        value = counts.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise CorpusError(f"selection count {field} must be a nonnegative integer")
        normalized_counts[field] = value
    if normalized_counts["input_rows"] != (
        normalized_counts["policy_excluded_rows"]
        + normalized_counts["included_before_dedupe"]
    ):
        raise CorpusError("selection counts violate input/exclusion invariant")
    if normalized_counts["included_before_dedupe"] != (
        normalized_counts["exact_duplicates_removed"]
        + normalized_counts["rows_after_dedupe"]
    ):
        raise CorpusError("selection counts violate dedupe invariant")
    if normalized_counts["rows_after_dedupe"] != (
        normalized_counts["rows_removed_by_cap"]
        + normalized_counts["frozen_rows"]
    ):
        raise CorpusError("selection counts violate cap invariant")

    return {
        "schema_version": SCHEMA_VERSION,
        "algorithm": SELECTION_ALGORITHM,
        "max_per_source_group": cap,
        "source_registry": source_reference,
        "clip_policy": clip_reference,
        "clip_rows": clip_by_id,
        "input_manifests": input_references,
        "input_manifest_hashes": {
            reference["sha256"] for reference in input_references
        },
        "selection_counts": normalized_counts,
    }


def verify_frozen_corpus(root: str | os.PathLike[str]) -> dict[str, Any]:
    """Verify a frozen corpus's complete hash and count contract."""

    corpus = Path(root).resolve()
    freeze_path = corpus / "freeze.json"
    try:
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorpusError(f"cannot read freeze.json: {exc}") from exc
    if freeze.get("schema_version") != SCHEMA_VERSION:
        raise CorpusError("unsupported freeze schema_version")
    _safe_id(freeze.get("freeze_id"), "freeze_id")
    if freeze.get("selection_algorithm") != SELECTION_ALGORITHM:
        raise CorpusError("unexpected selection algorithm")

    expected_files = {
        "manifest.csv",
        "sources.csv",
        "selection_policy.json",
    }
    bindings = freeze.get("files")
    if not isinstance(bindings, Mapping) or set(bindings) != expected_files:
        raise CorpusError("freeze.json file bindings are incomplete")
    bound_bytes: dict[str, bytes] = {}
    for relative, expected_hash in bindings.items():
        if not _HEX64.fullmatch(_text(expected_hash)):
            raise CorpusError(f"invalid bound hash for {relative}")
        file_path = corpus / relative
        if not file_path.is_file():
            raise CorpusError(f"missing bound file: {file_path}")
        try:
            data = file_path.read_bytes()
        except OSError as exc:
            raise CorpusError(f"cannot read bound file {file_path}: {exc}") from exc
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected_hash:
            raise CorpusError(
                f"bound file hash mismatch for {relative}: "
                f"freeze={expected_hash}, actual={actual}"
            )
        bound_bytes[relative] = data

    selection = _load_and_validate_selection_policy(
        corpus / "selection_policy.json",
        _bound_bytes=bound_bytes["selection_policy.json"],
    )
    if freeze.get("selection_algorithm") != selection["algorithm"]:
        raise CorpusError("freeze/selection policy algorithm mismatch")

    sources = validate_source_registry(
        corpus / "sources.csv", _bound_bytes=bound_bytes["sources.csv"]
    )
    sources_by_id = {source["source_id"]: source for source in sources}
    rows = _load_frozen_manifest(
        corpus / "manifest.csv", _bound_bytes=bound_bytes["manifest.csv"]
    )
    referenced_masks: set[str] = set()
    normalized_for_counts: list[dict[str, Any]] = []
    group_splits: dict[str, set[str]] = defaultdict(set)
    group_row_counts: Counter[str] = Counter()
    seen_sample_ids: set[str] = set()
    for line_no, row in enumerate(rows, start=2):
        sample_id = _safe_id(row.get("sample_id"), "sample_id")
        if sample_id in seen_sample_ids:
            raise CorpusError(f"duplicate frozen sample_id {sample_id!r}")
        seen_sample_ids.add(sample_id)
        source_id = _safe_id(row.get("source_id"), "source_id")
        if source_id not in sources_by_id:
            raise CorpusError(
                f"unknown source_id {source_id!r} at manifest line {line_no}"
            )
        source = sources_by_id[source_id]
        for field, expected in (
            ("clip_id", source["clip_id"]),
            ("source_group", source["source_group"]),
            ("group", source["source_group"]),
            ("domain", source["domain"]),
            ("source_asset_sha256", source["asset_sha256"]),
        ):
            if _text(row.get(field)) != expected:
                raise CorpusError(
                    f"{field} mismatch for sample {sample_id!r}"
                )
        if not _parse_bool(row.get("include"), field="include"):
            raise CorpusError("frozen manifest may contain only included rows")
        label = _text(row.get("label")).lower()
        if label not in VALID_LABELS:
            raise CorpusError(f"invalid frozen label for sample {sample_id!r}")
        split = _text(row.get("split")).lower()
        if split not in VALID_SPLITS:
            raise CorpusError(f"invalid split for sample {sample_id!r}")
        group_splits[source["source_group"]].add(split)
        group_row_counts[source["source_group"]] += 1
        if _text(row.get("review_status")).lower() != "accepted":
            raise CorpusError(f"sample {sample_id!r} is not accepted")
        if not _text(row.get("reviewer_id")):
            raise CorpusError(f"sample {sample_id!r} has no reviewer_id")
        _validate_iso8601(
            _text(row.get("reviewed_at")), field=f"{sample_id}.reviewed_at"
        )
        negative_kind = _text(row.get("negative_kind")).lower()
        object_class = _text(row.get("object_class"))
        junk_type = _text(row.get("junk_type"))
        if label == "confuser":
            _validate_negative_fields(negative_kind, object_class, junk_type)
        elif any((negative_kind, object_class, junk_type)):
            raise CorpusError(
                f"positive sample {sample_id!r} has negative subtype fields"
            )

        clip_id = source["clip_id"]
        policy_row = selection["clip_rows"].get(clip_id)
        if policy_row is None:
            raise CorpusError(
                f"sample {sample_id!r} references clip absent from selection policy"
            )
        if not policy_row["include"]:
            raise CorpusError(
                f"sample {sample_id!r} comes from policy-excluded clip {clip_id!r}"
            )
        for field in (
            "label",
            "split",
            "negative_kind",
            "object_class",
            "junk_type",
            "review_status",
            "reviewer_id",
            "reviewed_at",
        ):
            if _text(row.get(field)) != _text(policy_row.get(field)):
                raise CorpusError(
                    f"sample {sample_id!r} field {field} does not match clip policy"
                )
        input_manifest_hash = _text(row.get("input_manifest_sha256")).lower()
        if not _HEX64.fullmatch(input_manifest_hash):
            raise CorpusError(
                f"sample {sample_id!r} has invalid input_manifest_sha256"
            )
        if input_manifest_hash not in selection["input_manifest_hashes"]:
            raise CorpusError(
                f"sample {sample_id!r} references an input manifest digest "
                "absent from selection_policy.json"
            )

        relative = _text(row.get("mask_path"))
        if relative in referenced_masks:
            raise CorpusError(f"duplicate frozen mask_path {relative!r}")
        referenced_masks.add(relative)
        mask_file = _resolve_under(corpus, relative, field="mask_path")
        if not mask_file.is_file():
            raise CorpusError(f"missing frozen mask: {mask_file}")
        expected_mask_hash = _text(row.get("mask_sha256")).lower()
        if not _HEX64.fullmatch(expected_mask_hash):
            raise CorpusError(f"invalid mask_sha256 for sample {sample_id!r}")
        actual_mask_hash = sha256_file(mask_file)
        if expected_mask_hash != actual_mask_hash:
            raise CorpusError(f"mask hash mismatch for sample {sample_id!r}")
        mask = _load_binary_mask(mask_file)
        quality = analyze_mask(mask)
        for field, actual in (
            ("area", quality["area"]),
            ("bbox_x", quality["bbox_x"]),
            ("bbox_y", quality["bbox_y"]),
            ("bbox_w", quality["bbox_w"]),
            ("bbox_h", quality["bbox_h"]),
        ):
            if int(row[field]) != actual:
                raise CorpusError(
                    f"{field} mismatch for sample {sample_id!r}"
                )
        normalized_for_counts.append(
            {
                "source_id": source_id,
                "source_group": source["source_group"],
                "clip_id": source["clip_id"],
                "label": label,
                "split": split,
                "negative_kind": negative_kind,
                "mask_path": relative,
                "mask_sha256": expected_mask_hash,
            }
        )

    split_conflicts = {
        group: sorted(splits)
        for group, splits in group_splits.items()
        if len(splits) > 1
    }
    if split_conflicts:
        raise CorpusError(f"source_group spans splits: {split_conflicts}")
    over_cap = {
        group: count
        for group, count in group_row_counts.items()
        if count > selection["max_per_source_group"]
    }
    if over_cap:
        raise CorpusError(
            "frozen source_group exceeds selection cap: "
            + ", ".join(
                f"{group}={count}" for group, count in sorted(over_cap.items())
            )
        )
    if selection["selection_counts"]["frozen_rows"] != len(rows):
        raise CorpusError(
            "selection_policy frozen_rows does not match manifest row count"
        )

    actual_mask_files = {
        path.relative_to(corpus).as_posix()
        for path in (corpus / "masks").rglob("*")
        if path.is_file()
    }
    if actual_mask_files != referenced_masks:
        raise CorpusError(
            "frozen mask tree does not match manifest: "
            f"unreferenced={sorted(actual_mask_files - referenced_masks)}, "
            f"missing={sorted(referenced_masks - actual_mask_files)}"
        )
    actual_mask_set_hash = _mask_set_sha256(normalized_for_counts)
    if actual_mask_set_hash != freeze.get("mask_set_sha256"):
        raise CorpusError("mask_set_sha256 mismatch")
    actual_counts = _frozen_counts(normalized_for_counts)
    if actual_counts != freeze.get("counts"):
        raise CorpusError(
            f"freeze counts mismatch: expected={freeze.get('counts')}, "
            f"actual={actual_counts}"
        )
    if {row["source_id"] for row in normalized_for_counts} != set(sources_by_id):
        raise CorpusError("sources.csv contains unreferenced sources")
    return {
        "freeze_id": freeze["freeze_id"],
        "counts": actual_counts,
        "mask_set_sha256": actual_mask_set_hash,
        "verified": True,
    }


__all__ = [
    "CANDIDATE_FIELDS",
    "CorpusError",
    "FROZEN_MANIFEST_FIELDS",
    "POLICY_REQUIRED_FIELDS",
    "SCHEMA_VERSION",
    "SOURCE_FIELDS",
    "freeze_corpora",
    "ingest_manual_mask",
    "sha256_file",
    "validate_source_registry",
    "verify_frozen_corpus",
]
