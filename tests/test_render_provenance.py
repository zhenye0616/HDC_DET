import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hdc_det.render_provenance import (
    MANIFEST_FIELDS,
    POSE_CONVENTION,
    RenderProvenanceError,
    validate_render_sweep,
)


def _stable_hash(value):
    return hashlib.sha256(json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode()).hexdigest()


def _sweep(tmp_path: Path) -> Path:
    root = tmp_path / "renders"
    root.mkdir(parents=True)
    config = {
        "schema_version": 2,
        "model_filename": "mesh.stl",
        "model_sha256": "1" * 64,
        "mesh_id": "mesh-a",
        "mesh_lineage": "lineage-a",
        "asset_id": "asset-a",
        "alignment_deg": {"x": 90.0, "y": 0.0, "z": 0.0},
        "pose_convention": POSE_CONVENTION,
        "grid": {
            "yaw_step": 180.0,
            "pitch_step": 90.0,
            "roll_step": 180.0,
        },
        "resolution": 128,
        "render_count": 12,
        "blender_version": "4.5 test",
    }
    rows = []
    for yaw in (0.0, 180.0):
        for pitch in (-90.0, 0.0, 90.0):
            for roll in (0.0, 180.0):
                filename = f"y{yaw:g}_p{pitch:g}_r{roll:g}.png"
                pixels = np.zeros((128, 128, 4), dtype=np.uint8)
                pixels[40:88, 32:96, :3] = 255
                pixels[40:88, 32:96, 3] = 255
                Image.fromarray(pixels, "RGBA").save(root / filename)
                rows.append({
                    "filename": filename,
                    "png_sha256": hashlib.sha256(
                        (root / filename).read_bytes()
                    ).hexdigest(),
                    "yaw_deg": yaw,
                    "pitch_deg": pitch,
                    "roll_deg": roll,
                    "model_sha256": config["model_sha256"],
                    "align_x_deg": 90.0,
                    "align_y_deg": 0.0,
                    "align_z_deg": 0.0,
                    "mesh_id": "mesh-a",
                    "mesh_lineage": "lineage-a",
                    "asset_id": "asset-a",
                    "pose_convention": POSE_CONVENTION,
                })
    with (root / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(MANIFEST_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    config["manifest_sha256"] = hashlib.sha256(
        (root / "manifest.csv").read_bytes()
    ).hexdigest()
    config["config_sha256"] = _stable_hash(config)
    (root / "render_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n"
    )
    return root


def _rewrite_config(root: Path, mutate) -> None:
    path = root / "render_config.json"
    config = json.loads(path.read_text())
    mutate(config)
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


def _rebind_config_to_manifest(root: Path) -> None:
    path = root / "render_config.json"
    config = json.loads(path.read_text())
    config["manifest_sha256"] = hashlib.sha256(
        (root / "manifest.csv").read_bytes()
    ).hexdigest()
    config.pop("config_sha256", None)
    config["config_sha256"] = _stable_hash(config)
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


def test_valid_sweep_binds_geometry_alignment_and_pose_grid(tmp_path):
    root = _sweep(tmp_path)

    result = validate_render_sweep(
        root,
        expected_mesh_id="mesh-a",
        expected_mesh_lineage="lineage-a",
        expected_asset_id="asset-a",
    )

    assert result.render_count == 12
    assert result.resolution == 128
    assert result.alignment_deg == (90.0, 0.0, 0.0)
    assert result.grid_steps == (180.0, 90.0, 180.0)
    assert result.manifest_sha256
    assert result.config_file_sha256


def test_config_tamper_and_ledger_mismatch_fail_closed(tmp_path):
    root = _sweep(tmp_path)
    _rewrite_config(root, lambda config: config.update({"resolution": 256}))
    with pytest.raises(RenderProvenanceError, match="config hash mismatch"):
        validate_render_sweep(root)

    root = _sweep(tmp_path / "second")
    with pytest.raises(RenderProvenanceError, match="mesh_lineage mismatch"):
        validate_render_sweep(root, expected_mesh_lineage="different")


def test_manifest_identity_tamper_and_missing_png_fail_closed(tmp_path):
    root = _sweep(tmp_path)
    manifest = root / "manifest.csv"
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    rows[0]["model_sha256"] = "2" * 64
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    _rebind_config_to_manifest(root)
    with pytest.raises(RenderProvenanceError, match="model_sha256 differs"):
        validate_render_sweep(root)

    root = _sweep(tmp_path / "second")
    missing = next(root.glob("*.png"))
    missing.unlink()
    with pytest.raises(FileNotFoundError, match="render PNG missing"):
        validate_render_sweep(root)


def test_duplicate_or_incomplete_pose_grid_is_rejected(tmp_path):
    root = _sweep(tmp_path)
    manifest = root / "manifest.csv"
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    rows[-1]["yaw_deg"] = rows[0]["yaw_deg"]
    rows[-1]["pitch_deg"] = rows[0]["pitch_deg"]
    rows[-1]["roll_deg"] = rows[0]["roll_deg"]
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    _rebind_config_to_manifest(root)
    with pytest.raises(RenderProvenanceError, match="duplicate pose"):
        validate_render_sweep(root)


def test_render_bytes_and_directory_png_set_are_hash_bound(tmp_path):
    root = _sweep(tmp_path)
    image_path = next(root.glob("*.png"))
    image_path.write_bytes(b"not the registered render")
    with pytest.raises(RenderProvenanceError, match="PNG hash mismatch"):
        validate_render_sweep(root)

    root = _sweep(tmp_path / "second")
    extra = np.zeros((128, 128, 4), dtype=np.uint8)
    extra[40:80, 40:80, 3] = 255
    Image.fromarray(extra, "RGBA").save(root / "unlisted.png")
    with pytest.raises(RenderProvenanceError, match="PNG set does not match"):
        validate_render_sweep(root)


def test_legacy_sweep_without_config_is_not_silently_adopted(tmp_path):
    root = tmp_path / "legacy"
    root.mkdir()
    (root / "manifest.csv").write_text(
        "filename,yaw_deg,pitch_deg,roll_deg\nview.png,0,0,0\n"
    )
    (root / "view.png").write_bytes(b"legacy")

    with pytest.raises(FileNotFoundError, match="render config not found"):
        validate_render_sweep(root)
