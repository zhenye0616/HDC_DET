"""Fail-closed validation for provenance-bound silhouette render sweeps.

The PNG directory is useful only if every pose label refers to one known mesh,
one audited axis alignment, and one renderer contract.  This module validates
the ``manifest.csv`` + ``render_config.json`` pair emitted by
``tools/render_sweep.py`` before a multi-geometry candidate may consume it.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image, UnidentifiedImageError


SCHEMA_VERSION = 2
POSE_CONVENTION = (
    "camera_-Y__euler_XYZ_pitch_roll_yaw__static_alignment_prepose_v1"
)
CONFIG_FIELDS = frozenset({
    "schema_version",
    "model_filename",
    "model_sha256",
    "mesh_id",
    "mesh_lineage",
    "asset_id",
    "alignment_deg",
    "pose_convention",
    "grid",
    "resolution",
    "render_count",
    "blender_version",
    "manifest_sha256",
    "config_sha256",
})
MANIFEST_FIELDS = frozenset({
    "filename",
    "png_sha256",
    "yaw_deg",
    "pitch_deg",
    "roll_deg",
    "model_sha256",
    "align_x_deg",
    "align_y_deg",
    "align_z_deg",
    "mesh_id",
    "mesh_lineage",
    "asset_id",
    "pose_convention",
})
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class RenderProvenanceError(ValueError):
    """Raised when a render sweep cannot prove its pose/geometry identity."""


@dataclass(frozen=True, slots=True)
class RenderSweepProvenance:
    render_dir: Path
    manifest_path: Path
    manifest_sha256: str
    config_path: Path
    config_file_sha256: str
    config_sha256: str
    model_sha256: str
    mesh_id: str
    mesh_lineage: str
    asset_id: str
    pose_convention: str
    alignment_deg: tuple[float, float, float]
    grid_steps: tuple[float, float, float]
    resolution: int
    render_count: int
    blender_version: str


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_sha256(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _pairs_no_duplicates(
    pairs: Sequence[tuple[str, Any]],
) -> dict[str, Any]:
    keys = [key for key, _value in pairs]
    duplicates = sorted(
        key for key, count in Counter(keys).items() if count > 1
    )
    if duplicates:
        raise RenderProvenanceError(
            "render config repeats JSON keys: " + ", ".join(duplicates)
        )
    return dict(pairs)


def _read_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"render config not found: {path}")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_pairs_no_duplicates,
        )
    except json.JSONDecodeError as exc:
        raise RenderProvenanceError(
            f"invalid render config JSON {path}: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise RenderProvenanceError(f"render config must be an object: {path}")
    actual = set(value)
    if actual != CONFIG_FIELDS:
        raise RenderProvenanceError(
            f"render config schema mismatch: missing="
            f"{sorted(CONFIG_FIELDS - actual)}, extra="
            f"{sorted(actual - CONFIG_FIELDS)}"
        )
    return value


def _safe_id(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise RenderProvenanceError(
            f"{field} must be a non-empty stable identifier"
        )
    return value


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise RenderProvenanceError(f"{field} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise RenderProvenanceError(f"{field} must be numeric") from exc
    if not math.isfinite(number):
        raise RenderProvenanceError(f"{field} must be finite")
    return number


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise RenderProvenanceError(f"{field} must be a positive integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise RenderProvenanceError(
            f"{field} must be a positive integer"
        ) from exc
    if parsed <= 0 or str(parsed) != str(value):
        raise RenderProvenanceError(f"{field} must be a positive integer")
    return parsed


def _exact_keys(value: Any, keys: set[str], field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != keys:
        raise RenderProvenanceError(
            f"{field} must contain exactly {sorted(keys)}"
        )
    return value


def _expected_values(start: float, stop_exclusive: float, step: float) -> list[float]:
    count = int(round((stop_exclusive - start) / step))
    return [start + index * step for index in range(count)]


def _validate_config_hash(config: dict[str, Any]) -> str:
    claimed = config["config_sha256"]
    if not isinstance(claimed, str) or not _HEX64.fullmatch(claimed):
        raise RenderProvenanceError(
            "config_sha256 must be 64 lowercase hexadecimal characters"
        )
    payload = dict(config)
    payload.pop("config_sha256")
    actual = _stable_sha256(payload)
    if claimed != actual:
        raise RenderProvenanceError(
            f"render config hash mismatch: claimed={claimed}, actual={actual}"
        )
    return claimed


def validate_render_sweep(
    render_dir: str | os.PathLike[str],
    *,
    expected_mesh_id: str | None = None,
    expected_mesh_lineage: str | None = None,
    expected_asset_id: str | None = None,
) -> RenderSweepProvenance:
    """Validate a complete sweep and return its immutable identity summary."""

    root = Path(render_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"render directory not found: {root}")
    config_path = root / "render_config.json"
    manifest_path = root / "manifest.csv"
    config = _read_config(config_path)
    if config["schema_version"] != SCHEMA_VERSION:
        raise RenderProvenanceError(
            f"unsupported render schema {config['schema_version']!r}"
        )
    config_sha256 = _validate_config_hash(config)

    model_filename = config["model_filename"]
    if (
        not isinstance(model_filename, str)
        or not model_filename
        or Path(model_filename).name != model_filename
    ):
        raise RenderProvenanceError("model_filename must be a basename")
    model_sha256 = config["model_sha256"]
    if not isinstance(model_sha256, str) or not _HEX64.fullmatch(model_sha256):
        raise RenderProvenanceError(
            "model_sha256 must be 64 lowercase hexadecimal characters"
        )
    mesh_id = _safe_id(config["mesh_id"], "mesh_id")
    mesh_lineage = _safe_id(config["mesh_lineage"], "mesh_lineage")
    asset_id = _safe_id(config["asset_id"], "asset_id")
    for expected, actual, field in (
        (expected_mesh_id, mesh_id, "mesh_id"),
        (expected_mesh_lineage, mesh_lineage, "mesh_lineage"),
        (expected_asset_id, asset_id, "asset_id"),
    ):
        if expected is not None and expected != actual:
            raise RenderProvenanceError(
                f"render config {field} mismatch: ledger={expected!r}, "
                f"config={actual!r}"
            )

    pose_convention = config["pose_convention"]
    if pose_convention != POSE_CONVENTION:
        raise RenderProvenanceError(
            f"unsupported pose_convention {pose_convention!r}"
        )
    alignment = _exact_keys(
        config["alignment_deg"], {"x", "y", "z"}, "alignment_deg"
    )
    alignment_deg = tuple(
        _finite(alignment[axis], f"alignment_deg.{axis}")
        for axis in ("x", "y", "z")
    )
    grid = _exact_keys(
        config["grid"],
        {"yaw_step", "pitch_step", "roll_step"},
        "grid",
    )
    grid_steps = tuple(
        _finite(grid[field], f"grid.{field}")
        for field in ("yaw_step", "pitch_step", "roll_step")
    )
    for name, step, span in zip(
        ("yaw", "pitch", "roll"), grid_steps, (360.0, 180.0, 360.0)
    ):
        if step <= 0 or not math.isclose(
            span / step, round(span / step), rel_tol=0.0, abs_tol=1e-9
        ):
            raise RenderProvenanceError(
                f"grid.{name}_step must be positive and divide {span:g}"
            )
    resolution = _positive_int(config["resolution"], "resolution")
    if resolution < 64:
        raise RenderProvenanceError(
            "resolution must be at least the 64-pixel canonical size"
        )
    render_count = _positive_int(config["render_count"], "render_count")
    blender_version = config["blender_version"]
    if not isinstance(blender_version, str) or not blender_version.strip():
        raise RenderProvenanceError("blender_version is required")

    if not manifest_path.is_file():
        raise FileNotFoundError(f"render manifest not found: {manifest_path}")
    claimed_manifest_sha256 = config["manifest_sha256"]
    if (
        not isinstance(claimed_manifest_sha256, str)
        or not _HEX64.fullmatch(claimed_manifest_sha256)
    ):
        raise RenderProvenanceError(
            "manifest_sha256 must be 64 lowercase hexadecimal characters"
        )
    actual_manifest_sha256 = sha256_file(manifest_path)
    if claimed_manifest_sha256 != actual_manifest_sha256:
        raise RenderProvenanceError(
            "render manifest hash mismatch: "
            f"config={claimed_manifest_sha256}, actual={actual_manifest_sha256}"
        )
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or ())
        if len(fields) != len(set(fields)):
            raise RenderProvenanceError("render manifest repeats header fields")
        missing = MANIFEST_FIELDS - set(fields)
        if missing:
            raise RenderProvenanceError(
                "render manifest missing provenance columns: "
                + ", ".join(sorted(missing))
            )
        rows = list(reader)
    if len(rows) != render_count:
        raise RenderProvenanceError(
            f"render count mismatch: config={render_count}, manifest={len(rows)}"
        )

    yaw_step, pitch_step, roll_step = grid_steps
    expected_poses = {
        (yaw, pitch, roll)
        for yaw in _expected_values(0.0, 360.0, yaw_step)
        for pitch in _expected_values(-90.0, 90.0 + pitch_step, pitch_step)
        for roll in _expected_values(0.0, 360.0, roll_step)
    }
    if len(expected_poses) != render_count:
        raise RenderProvenanceError(
            f"render_count {render_count} does not match configured grid "
            f"size {len(expected_poses)}"
        )
    actual_poses: set[tuple[float, float, float]] = set()
    seen_filenames: set[str] = set()
    for line_number, row in enumerate(rows, start=2):
        location = f"{manifest_path}:{line_number}"
        filename = (row.get("filename") or "").strip()
        relative = Path(filename)
        if (
            not filename
            or relative.is_absolute()
            or relative.name != filename
            or relative.suffix.lower() != ".png"
        ):
            raise RenderProvenanceError(
                f"{location}: filename must be one PNG basename"
            )
        if filename in seen_filenames:
            raise RenderProvenanceError(f"{location}: duplicate filename")
        seen_filenames.add(filename)
        image_path = (root / relative).resolve()
        try:
            image_path.relative_to(root)
        except ValueError as exc:  # defensive; basename rule already blocks it.
            raise RenderProvenanceError(
                f"{location}: filename escapes render directory"
            ) from exc
        if not image_path.is_file():
            raise FileNotFoundError(f"{location}: render PNG missing: {image_path}")
        declared_png_sha256 = (row.get("png_sha256") or "").strip()
        if not _HEX64.fullmatch(declared_png_sha256):
            raise RenderProvenanceError(
                f"{location}: png_sha256 must be 64 lowercase hexadecimal characters"
            )
        actual_png_sha256 = sha256_file(image_path)
        if declared_png_sha256 != actual_png_sha256:
            raise RenderProvenanceError(
                f"{location}: render PNG hash mismatch for {filename}"
            )
        try:
            with Image.open(image_path) as image:
                image.load()
                if image.format != "PNG":
                    raise RenderProvenanceError(
                        f"{location}: render must decode as PNG"
                    )
                if image.size != (resolution, resolution):
                    raise RenderProvenanceError(
                        f"{location}: render size {image.size} does not match "
                        f"configured {(resolution, resolution)}"
                    )
                if "A" not in image.getbands():
                    raise RenderProvenanceError(
                        f"{location}: render must have an alpha channel"
                    )
                alpha_min, alpha_max = image.getchannel("A").getextrema()
                if alpha_max == 0 or alpha_min != 0:
                    raise RenderProvenanceError(
                        f"{location}: alpha must contain foreground and background"
                    )
        except (OSError, UnidentifiedImageError) as exc:
            raise RenderProvenanceError(
                f"{location}: render PNG cannot be decoded"
            ) from exc

        pose = tuple(
            _finite(row.get(field), f"{location}:{field}")
            for field in ("yaw_deg", "pitch_deg", "roll_deg")
        )
        if pose in actual_poses:
            raise RenderProvenanceError(f"{location}: duplicate pose row {pose}")
        actual_poses.add(pose)
        expected_values = {
            "model_sha256": model_sha256,
            "mesh_id": mesh_id,
            "mesh_lineage": mesh_lineage,
            "asset_id": asset_id,
            "pose_convention": pose_convention,
        }
        for field, expected in expected_values.items():
            if row.get(field) != expected:
                raise RenderProvenanceError(
                    f"{location}: {field} differs from render config"
                )
        for field, expected in zip(
            ("align_x_deg", "align_y_deg", "align_z_deg"), alignment_deg
        ):
            actual = _finite(row.get(field), f"{location}:{field}")
            if not math.isclose(
                actual, expected, rel_tol=0.0, abs_tol=1e-9
            ):
                raise RenderProvenanceError(
                    f"{location}: {field} differs from render config"
                )
    if actual_poses != expected_poses:
        missing_count = len(expected_poses - actual_poses)
        extra_count = len(actual_poses - expected_poses)
        raise RenderProvenanceError(
            f"render pose grid mismatch: missing={missing_count}, "
            f"extra={extra_count}"
        )

    actual_pngs = {path.name for path in root.glob("*.png") if path.is_file()}
    if seen_filenames != actual_pngs:
        raise RenderProvenanceError(
            "render directory PNG set does not match manifest: "
            f"unlisted={sorted(actual_pngs - seen_filenames)}, "
            f"missing={sorted(seen_filenames - actual_pngs)}"
        )

    return RenderSweepProvenance(
        render_dir=root,
        manifest_path=manifest_path,
        manifest_sha256=actual_manifest_sha256,
        config_path=config_path,
        config_file_sha256=sha256_file(config_path),
        config_sha256=config_sha256,
        model_sha256=model_sha256,
        mesh_id=mesh_id,
        mesh_lineage=mesh_lineage,
        asset_id=asset_id,
        pose_convention=pose_convention,
        alignment_deg=alignment_deg,
        grid_steps=grid_steps,
        resolution=resolution,
        render_count=render_count,
        blender_version=blender_version,
    )


__all__ = [
    "CONFIG_FIELDS",
    "MANIFEST_FIELDS",
    "POSE_CONVENTION",
    "RenderProvenanceError",
    "RenderSweepProvenance",
    "validate_render_sweep",
]
