"""One-way upgrade of trusted render sweeps from provenance schema 1 to 2.

Schema 1 bound the mesh, pose grid, manifest, and render configuration, but it
did not bind the bytes of each PNG.  This module adds those per-image hashes
without rerendering.  It fails closed, keeps the original files intact until
all upgraded products have been prepared, and rolls back if final validation
fails.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from PIL import Image, UnidentifiedImageError

from .render_provenance import (
    MANIFEST_FIELDS,
    RenderProvenanceError,
    sha256_file,
    validate_render_sweep,
)


V1_CONFIG_FIELDS = frozenset({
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
    "config_sha256",
})
V1_MANIFEST_FIELDS = MANIFEST_FIELDS - {"png_sha256"}


def _v1_pairs_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous legacy JSON instead of accepting the last value."""

    duplicates = sorted(
        key for key, count in Counter(key for key, _ in pairs).items() if count > 1
    )
    if duplicates:
        raise RenderProvenanceError(
            "schema-1 render config repeats JSON keys: " + ", ".join(duplicates)
        )
    return dict(pairs)


def _stable_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_stage(directory: Path, *, suffix: str, payload: bytes) -> Path:
    descriptor, name = tempfile.mkstemp(
        dir=directory,
        prefix=".render-upgrade-",
        suffix=suffix,
    )
    staged = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return staged


def _read_v1(root: Path) -> tuple[dict[str, Any], list[dict[str, str]]]:
    config_path = root / "render_config.json"
    manifest_path = root / "manifest.csv"
    try:
        config = json.loads(
            config_path.read_text(encoding="utf-8"),
            object_pairs_hook=_v1_pairs_no_duplicates,
        )
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise RenderProvenanceError(
            f"cannot read schema-1 render config: {config_path}"
        ) from exc
    if not isinstance(config, dict) or set(config) != V1_CONFIG_FIELDS:
        raise RenderProvenanceError(
            "schema-1 render config has unexpected or missing fields"
        )
    if config.get("schema_version") != 1:
        raise RenderProvenanceError(
            f"render sweep is not schema 1: {config.get('schema_version')!r}"
        )
    claimed = config.get("config_sha256")
    unhashed = dict(config)
    unhashed.pop("config_sha256", None)
    actual = _stable_sha256(unhashed)
    if claimed != actual:
        raise RenderProvenanceError(
            f"schema-1 config hash mismatch: claimed={claimed}, actual={actual}"
        )

    try:
        with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or ())
            if len(fields) != len(set(fields)) or set(fields) != V1_MANIFEST_FIELDS:
                raise RenderProvenanceError(
                    "schema-1 manifest has unexpected, duplicate, or missing fields"
                )
            rows = list(reader)
    except FileNotFoundError as exc:
        raise RenderProvenanceError(
            f"schema-1 manifest not found: {manifest_path}"
        ) from exc
    if len(rows) != config.get("render_count"):
        raise RenderProvenanceError(
            "schema-1 manifest row count differs from render config"
        )
    return config, rows


def _encode_manifest(
    root: Path,
    config: Mapping[str, Any],
    rows: list[dict[str, str]],
) -> bytes:
    fields = [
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
    ]
    rendered_names: set[str] = set()
    upgraded: list[dict[str, str]] = []
    resolution = config.get("resolution")
    for line_number, row in enumerate(rows, start=2):
        filename = (row.get("filename") or "").strip()
        relative = Path(filename)
        if (
            not filename
            or relative.is_absolute()
            or relative.name != filename
            or relative.suffix.lower() != ".png"
            or filename in rendered_names
        ):
            raise RenderProvenanceError(
                f"schema-1 manifest line {line_number} has unsafe/duplicate PNG"
            )
        rendered_names.add(filename)
        image_path = root / filename
        try:
            with Image.open(image_path) as image:
                image.load()
                if image.format != "PNG":
                    raise RenderProvenanceError(
                        f"schema-1 render is not PNG: {image_path}"
                    )
                if image.size != (resolution, resolution):
                    raise RenderProvenanceError(
                        f"schema-1 render size mismatch: {image_path}"
                    )
                if "A" not in image.getbands():
                    raise RenderProvenanceError(
                        f"schema-1 render lacks alpha: {image_path}"
                    )
                alpha_min, alpha_max = image.getchannel("A").getextrema()
                if alpha_min != 0 or alpha_max == 0:
                    raise RenderProvenanceError(
                        f"schema-1 render alpha lacks foreground/background: {image_path}"
                    )
        except (FileNotFoundError, OSError, UnidentifiedImageError) as exc:
            raise RenderProvenanceError(
                f"schema-1 render cannot be decoded: {image_path}"
            ) from exc
        upgraded.append({
            field: sha256_file(image_path) if field == "png_sha256" else row[field]
            for field in fields
        })

    actual_pngs = {path.name for path in root.glob("*.png") if path.is_file()}
    if actual_pngs != rendered_names:
        raise RenderProvenanceError(
            "schema-1 render directory contains unlisted or missing PNGs"
        )

    import io

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(upgraded)
    return stream.getvalue().encode("utf-8")


def upgrade_render_sweep_v1(render_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Upgrade one schema-1 sweep in place and return a hash audit record."""

    root = Path(render_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"render directory not found: {root}")
    config_path = root / "render_config.json"
    manifest_path = root / "manifest.csv"
    old_config_bytes = config_path.read_bytes()
    old_manifest_bytes = manifest_path.read_bytes()
    old_config_sha = hashlib.sha256(old_config_bytes).hexdigest()
    old_manifest_sha = hashlib.sha256(old_manifest_bytes).hexdigest()

    config, rows = _read_v1(root)
    manifest_bytes = _encode_manifest(root, config, rows)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    upgraded_config = dict(config)
    upgraded_config["schema_version"] = 2
    upgraded_config["manifest_sha256"] = manifest_sha
    upgraded_config.pop("config_sha256")
    upgraded_config["config_sha256"] = _stable_sha256(upgraded_config)
    config_bytes = (
        json.dumps(upgraded_config, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")

    staged_manifest = _atomic_stage(root, suffix=".csv", payload=manifest_bytes)
    staged_config = _atomic_stage(root, suffix=".json", payload=config_bytes)
    try:
        os.replace(staged_manifest, manifest_path)
        os.replace(staged_config, config_path)
        try:
            provenance = validate_render_sweep(root)
        except BaseException:
            manifest_path.write_bytes(old_manifest_bytes)
            config_path.write_bytes(old_config_bytes)
            raise
    finally:
        staged_manifest.unlink(missing_ok=True)
        staged_config.unlink(missing_ok=True)

    return {
        "render_dir": str(root),
        "schema_from": 1,
        "schema_to": 2,
        "render_count": provenance.render_count,
        "old_manifest_sha256": old_manifest_sha,
        "new_manifest_sha256": provenance.manifest_sha256,
        "old_config_file_sha256": old_config_sha,
        "new_config_file_sha256": provenance.config_file_sha256,
        "config_sha256": provenance.config_sha256,
    }


__all__ = ["upgrade_render_sweep_v1"]
