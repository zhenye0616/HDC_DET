"""Shared fail-closed checks for Shahed-136 positive-memory inputs."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any, Mapping


TARGET_CLASS_ID = "shahed_136"
_NEGATIVE_FIELDS = ("negative_kind", "junk_type")


def canonical_class_id(value: Any) -> str:
    return "_".join(
        part
        for part in "".join(
            character.lower() if character.isalnum() else " "
            for character in str(value or "").strip()
        ).split()
        if part
    )


def validate_positive_markers(
    row: Mapping[str, Any],
    *,
    location: str,
    allowed_families: set[str] | frozenset[str] | None = None,
) -> None:
    """Reject explicit negative, wrong-class, or degraded row markers.

    These columns are optional for compatibility with the established source
    ledgers.  If a producer supplies one, however, it must agree with a clean
    Shahed-136 positive.  Unknown extra columns therefore cannot smuggle a
    confuser or blurred render into a builder that reads only the core schema.
    """

    normalized = {
        str(key): str(value or "").strip() for key, value in row.items()
    }
    family = normalized.get("family", "").casefold()
    if family and allowed_families is not None and family not in allowed_families:
        raise ValueError(
            f"{location}: family {family!r} is not an allowed clean positive family"
        )
    if normalized.get("aug_mode", ""):
        raise ValueError(f"{location}: degraded render augmentation is forbidden")
    quality = normalized.get("quality", "").casefold()
    if any(token in quality for token in ("degraded", "blur", "pixelated")):
        raise ValueError(f"{location}: degraded render quality is forbidden")

    label = canonical_class_id(normalized.get("label", ""))
    if label and label not in {"pos", "positive", TARGET_CLASS_ID}:
        raise ValueError(
            f"{location}: label {normalized.get('label')!r} is not positive"
        )
    role = normalized.get("role", "").casefold()
    if role and role != "positive":
        raise ValueError(f"{location}: role {role!r} is not positive")
    for field in _NEGATIVE_FIELDS:
        if normalized.get(field, ""):
            raise ValueError(
                f"{location}: positive memory must leave {field} empty"
            )
    for field in ("class_id", "airframe_identity", "object_class"):
        identity = canonical_class_id(normalized.get(field, ""))
        if identity and identity != TARGET_CLASS_ID:
            raise ValueError(
                f"{location}: {field} must identify {TARGET_CLASS_ID!r}, "
                f"got {normalized.get(field)!r}"
            )


def validate_clean_render_manifest(
    manifest_path: str | os.PathLike[str],
) -> None:
    """Reject augmented, negative, or wrong-class rows in a render sweep."""

    path = Path(manifest_path).expanduser().resolve()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or ())
        if len(fields) != len(set(fields)):
            raise ValueError(f"{path}: render manifest repeats header fields")
        for line_number, row in enumerate(reader, start=2):
            validate_positive_markers(
                row,
                location=f"{path}:{line_number}",
                allowed_families={"render"},
            )


__all__ = [
    "TARGET_CLASS_ID",
    "canonical_class_id",
    "validate_clean_render_manifest",
    "validate_positive_markers",
]

