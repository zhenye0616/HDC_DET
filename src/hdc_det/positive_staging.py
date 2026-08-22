"""Fail-closed helpers for review-only real-positive mask staging.

This module deliberately has no bank-writing API.  It verifies byte-pinned
source photos, enforces whole source-group split reservations, and validates
recorded segmentation prompts before model inference.
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Callable
import uuid

from hdc_det.descriptor_ablation import canonical_source_group_id


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
PROMPT_SCHEMA_VERSION = 1
TARGET_IDENTITY = "shahed-136"


@dataclass(frozen=True)
class PositiveSource:
    asset_id: str
    path: Path
    sha256: str
    width: int
    height: int
    source_group: str
    reserved_split: str
    identity_confidence: str
    physical_status: str
    view_aspect: str
    license_id: str
    landing_url: str


@dataclass(frozen=True)
class PromptSpec:
    asset_id: str
    bbox_xyxy: tuple[float, float, float, float]
    positive_points: tuple[tuple[float, float], ...]
    negative_points: tuple[tuple[float, float], ...]
    selected_mask_index: int | None
    intended_use: str


def sha256_file(path: Path | str, *, chunk_size: int = 1024 * 1024) -> str:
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


def load_reserved_sources(
    provenance_csv: Path | str,
    *,
    reserved_split: str,
    source_root: Path | str | None = None,
) -> tuple[PositiveSource, ...]:
    """Verify all originals, then return exactly one reserved split.

    Rows outside the requested split are hashed and dimension metadata is
    checked, but they are never returned to the segmentation caller. Every
    source group must have one reservation; a group split across candidate and
    held-out fails closed.
    """

    if reserved_split not in {"candidate_bank", "held_out"}:
        raise ValueError(f"unsupported reserved_split {reserved_split!r}")

    provenance = Path(provenance_csv).resolve()
    root = Path(source_root).resolve() if source_root else provenance.parent
    records: list[PositiveSource] = []
    group_splits: dict[str, str] = {}
    seen_ids: set[str] = set()
    with provenance.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for line, row in enumerate(reader, start=2):
            location = f"{provenance}:{line}"
            asset_id = _required_text(row, "asset_id", location)
            if asset_id in seen_ids:
                raise ValueError(f"{location}: duplicate asset_id {asset_id}")
            seen_ids.add(asset_id)
            filename = _required_text(row, "local_filename", location)
            if Path(filename).name != filename:
                raise ValueError(f"{location}: local_filename must be a root-level name")
            digest = _required_text(row, "sha256", location)
            if _SHA256.fullmatch(digest) is None:
                raise ValueError(f"{location}: invalid SHA-256")
            path = root / filename
            if not path.is_file() or sha256_file(path) != digest:
                raise ValueError(f"{location}: source bytes do not match {digest}")
            try:
                width, height = int(row["width"]), int(row["height"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{location}: invalid source dimensions") from exc
            if width <= 0 or height <= 0:
                raise ValueError(f"{location}: invalid source dimensions")
            group = _required_text(row, "source_group", location)
            split = _required_text(row, "reserved_split", location)
            if split not in {"candidate_bank", "held_out"}:
                raise ValueError(f"{location}: unsupported reserved_split {split!r}")
            prior = group_splits.setdefault(group, split)
            if prior != split:
                raise ValueError(f"{location}: source group {group!r} crosses splits")
            record = PositiveSource(
                asset_id=asset_id,
                path=path,
                sha256=digest,
                width=width,
                height=height,
                source_group=group,
                reserved_split=split,
                identity_confidence=_required_text(row, "identity_confidence", location),
                physical_status=_required_text(row, "physical_status", location),
                view_aspect=_required_text(row, "view_aspect", location),
                license_id=_required_text(row, "license_id", location),
                landing_url=_required_text(row, "landing_url", location),
            )
            if split == reserved_split:
                records.append(record)
    if not records:
        raise ValueError(f"no {reserved_split} sources in {provenance}")
    return tuple(records)


def load_candidate_sources(
    provenance_csv: Path | str,
    *,
    source_root: Path | str | None = None,
) -> tuple[PositiveSource, ...]:
    """Backward-compatible candidate-bank-only source loader."""

    return load_reserved_sources(
        provenance_csv,
        reserved_split="candidate_bank",
        source_root=source_root,
    )


def _point(value: Any, *, width: int, height: int, location: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{location}: point must be [x,y]")
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{location}: point must be numeric") from exc
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"{location}: point outside source image")
    return x, y


def load_prompts(
    prompts_json: Path | str,
    sources: tuple[PositiveSource, ...],
) -> tuple[PromptSpec, ...]:
    """Load one exact, bounded prompt for every candidate source."""

    path = Path(prompts_json).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != PROMPT_SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported prompt schema")
    if payload.get("target_identity") != TARGET_IDENTITY:
        raise ValueError(f"{path}: target_identity must be {TARGET_IDENTITY!r}")
    raw_records = payload.get("prompts")
    if not isinstance(raw_records, list):
        raise ValueError(f"{path}: prompts must be a list")
    source_index = {record.asset_id: record for record in sources}
    prompts: dict[str, PromptSpec] = {}
    for index, raw in enumerate(raw_records):
        location = f"{path}:prompts[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{location}: prompt must be an object")
        asset_id = str(raw.get("asset_id", "")).strip()
        if asset_id not in source_index:
            raise ValueError(f"{location}: prompt is not in the selected reserved split")
        if asset_id in prompts:
            raise ValueError(f"{location}: duplicate prompt for {asset_id}")
        source = source_index[asset_id]
        box = raw.get("bbox_xyxy")
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError(f"{location}: bbox_xyxy must have four numbers")
        try:
            x1, y1, x2, y2 = (float(value) for value in box)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{location}: invalid bbox_xyxy") from exc
        if not (0 <= x1 < x2 <= source.width and 0 <= y1 < y2 <= source.height):
            raise ValueError(f"{location}: bbox_xyxy outside source image")
        positive = tuple(
            _point(value, width=source.width, height=source.height, location=location)
            for value in raw.get("positive_points", [])
        )
        negative = tuple(
            _point(value, width=source.width, height=source.height, location=location)
            for value in raw.get("negative_points", [])
        )
        if not positive:
            raise ValueError(f"{location}: at least one positive point is required")
        selected = raw.get("selected_mask_index")
        if selected is not None and selected not in {0, 1, 2}:
            raise ValueError(f"{location}: selected_mask_index must be 0, 1, 2, or null")
        intended = str(raw.get("intended_use", "")).strip()
        if intended not in {
            "display_candidate",
            "occluded_diagnostic_only",
            "heldout_display_evaluation",
            "heldout_field_evaluation",
            "heldout_diagnostic_only",
        }:
            raise ValueError(f"{location}: invalid intended_use")
        prompts[asset_id] = PromptSpec(
            asset_id=asset_id,
            bbox_xyxy=(x1, y1, x2, y2),
            positive_points=positive,
            negative_points=negative,
            selected_mask_index=selected,
            intended_use=intended,
        )
    missing = set(source_index) - set(prompts)
    if missing:
        raise ValueError(f"{path}: missing candidate prompts: {sorted(missing)}")
    return tuple(prompts[record.asset_id] for record in sources)


def assert_review_only_output(
    output: Path | str,
    *,
    source_root: Path | str,
    repository_root: Path | str,
) -> Path:
    """Reject frozen, bank-source, evaluation, or source-overwrite targets."""

    out = Path(output).resolve()
    source = Path(source_root).resolve()
    repo = Path(repository_root).resolve()
    if out == source or out in source.parents:
        raise RuntimeError(
            "refusing to overwrite the positive source directory or an ancestor"
        )
    for candidate in (out, *out.parents):
        if (candidate / "freeze.json").is_file():
            raise RuntimeError(f"refusing output below frozen corpus {candidate}")
    if out.is_dir() and next(out.rglob("freeze.json"), None) is not None:
        raise RuntimeError("refusing output that contains a frozen corpus")
    for forbidden in (repo / "data" / "bank_sources", repo / "data" / "evaluation"):
        try:
            out.relative_to(forbidden.resolve())
        except ValueError:
            continue
        raise RuntimeError(f"refusing review output under protected path {forbidden}")
    return out


def evaluation_query_role(review_status: str) -> str:
    """Map an explicit visual-review status to its evaluation-only role."""

    if review_status == "heldout_eval_pass":
        return "accepted_clean"
    if review_status.startswith("diagnostic_only_"):
        return "diagnostic_only"
    if review_status.startswith("visual_reject_"):
        return "rejected"
    return "not_evaluation"


def validate_indivisible_group_roles(
    sources: tuple[PositiveSource, ...],
    review_status_by_asset: dict[str, str],
) -> None:
    """Fail if members of one source group receive different eval roles."""

    group_roles: dict[str, set[str]] = {}
    for source in sources:
        if source.asset_id not in review_status_by_asset:
            raise ValueError(f"missing review status for {source.asset_id}")
        role = evaluation_query_role(review_status_by_asset[source.asset_id])
        group = canonical_source_group_id(source.source_group)
        group_roles.setdefault(group, set()).add(role)
    crossed = {group: roles for group, roles in group_roles.items() if len(roles) != 1}
    if crossed:
        raise ValueError(
            "held-out source groups cannot cross evaluation roles: "
            + ", ".join(
                f"{group}={sorted(roles)}" for group, roles in sorted(crossed.items())
            )
        )


def publish_directory_transactionally(
    destination: Path | str,
    *,
    overwrite: bool,
    build: Callable[[Path], None],
    validate: Callable[[Path], None],
    _replace: Callable[[str | os.PathLike[str], str | os.PathLike[str]], None] = os.replace,
) -> Path:
    """Build a complete tree, validate it, then publish with rollback.

    ``build`` only sees a fresh sibling temporary directory. A non-empty
    destination is rejected unless ``overwrite`` is explicit. When replacing
    an existing tree, two same-filesystem atomic renames are used: the old
    tree moves to a private backup, then the validated temporary tree moves to
    the destination. If the second rename fails, the backup is restored before
    the error is returned. Temporary and backup trees are removed on every
    successful or recoverable failure path.

    ``_replace`` exists solely for deterministic rollback tests.
    """

    target = Path(destination).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not target.is_dir():
        raise RuntimeError(f"staging destination is not a directory: {target}")
    if target.is_dir() and any(target.iterdir()) and not overwrite:
        raise RuntimeError(
            f"staging destination is non-empty; pass --overwrite: {target}"
        )

    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{target.name}.tmp-",
            dir=target.parent,
        )
    ).resolve()
    backup = target.parent / f".{target.name}.backup-{uuid.uuid4().hex}"
    had_target = target.exists()
    target_moved = False
    try:
        build(temporary)
        validate(temporary)
        if had_target:
            _replace(target, backup)
            target_moved = True
        try:
            _replace(temporary, target)
        except BaseException as publish_error:
            rollback_error: BaseException | None = None
            if target_moved:
                try:
                    _replace(backup, target)
                    target_moved = False
                except BaseException as exc:  # pragma: no cover - catastrophic FS failure
                    rollback_error = exc
            if temporary.exists():
                shutil.rmtree(temporary)
            if rollback_error is not None:
                raise RuntimeError(
                    f"publishing {target} failed and rollback also failed; "
                    f"backup remains at {backup}"
                ) from rollback_error
            raise publish_error
        if backup.exists():
            shutil.rmtree(backup)
        return target
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        if target_moved and backup.exists() and not target.exists():
            _replace(backup, target)
        elif backup.exists() and target.exists():
            shutil.rmtree(backup)
        raise


__all__ = [
    "PROMPT_SCHEMA_VERSION",
    "TARGET_IDENTITY",
    "PositiveSource",
    "PromptSpec",
    "assert_review_only_output",
    "evaluation_query_role",
    "load_candidate_sources",
    "load_reserved_sources",
    "load_prompts",
    "publish_directory_transactionally",
    "sha256_file",
    "validate_indivisible_group_roles",
]
