import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hdc_det.render_provenance import POSE_CONVENTION, RenderProvenanceError
from hdc_det.render_upgrade import upgrade_render_sweep_v1


def _stable(value: dict) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()).hexdigest()


def _fixture(root: Path) -> Path:
    root.mkdir()
    alpha = np.zeros((64, 64), dtype=np.uint8)
    alpha[20:44, 12:52] = 255
    rows = []
    for index, pitch in enumerate((-90, 90)):
        filename = f"pose-{index}.png"
        rgba = np.zeros((64, 64, 4), dtype=np.uint8)
        rgba[..., :3] = 255
        rgba[..., 3] = alpha
        Image.fromarray(rgba, "RGBA").save(root / filename)
        rows.append({
            "filename": filename,
            "yaw_deg": 0,
            "pitch_deg": pitch,
            "roll_deg": 0,
            "model_sha256": "a" * 64,
            "align_x_deg": 0,
            "align_y_deg": 0,
            "align_z_deg": 0,
            "mesh_id": "mesh",
            "mesh_lineage": "lineage",
            "asset_id": "asset",
            "pose_convention": POSE_CONVENTION,
        })
    with (root / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    config = {
        "schema_version": 1,
        "model_filename": "model.obj",
        "model_sha256": "a" * 64,
        "mesh_id": "mesh",
        "mesh_lineage": "lineage",
        "asset_id": "asset",
        "alignment_deg": {"x": 0, "y": 0, "z": 0},
        "pose_convention": POSE_CONVENTION,
        "grid": {"yaw_step": 360, "pitch_step": 180, "roll_step": 360},
        "resolution": 64,
        "render_count": 2,
        "blender_version": "test",
    }
    config["config_sha256"] = _stable(config)
    (root / "render_config.json").write_text(json.dumps(config))
    return root


def test_upgrade_binds_each_png_and_validates(tmp_path: Path) -> None:
    root = _fixture(tmp_path / "renders")
    audit = upgrade_render_sweep_v1(root)
    assert audit["schema_to"] == 2
    with (root / "manifest.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert all(len(row["png_sha256"]) == 64 for row in rows)
    assert json.loads((root / "render_config.json").read_text())["schema_version"] == 2


def test_upgrade_refuses_tampered_v1_config_without_writes(tmp_path: Path) -> None:
    root = _fixture(tmp_path / "renders")
    manifest_before = (root / "manifest.csv").read_bytes()
    config = json.loads((root / "render_config.json").read_text())
    config["resolution"] = 128
    (root / "render_config.json").write_text(json.dumps(config))
    config_before = (root / "render_config.json").read_bytes()
    with pytest.raises(RenderProvenanceError, match="config hash mismatch"):
        upgrade_render_sweep_v1(root)
    assert (root / "manifest.csv").read_bytes() == manifest_before
    assert (root / "render_config.json").read_bytes() == config_before


def test_upgrade_refuses_duplicate_v1_json_keys_without_writes(
    tmp_path: Path,
) -> None:
    root = _fixture(tmp_path / "renders")
    manifest_before = (root / "manifest.csv").read_bytes()
    config_path = root / "render_config.json"
    ambiguous = config_path.read_text().replace(
        '"schema_version": 1',
        '"schema_version": 1, "schema_version": 1',
        1,
    )
    config_path.write_text(ambiguous)
    config_before = config_path.read_bytes()

    with pytest.raises(RenderProvenanceError, match="repeats JSON keys"):
        upgrade_render_sweep_v1(root)

    assert (root / "manifest.csv").read_bytes() == manifest_before
    assert config_path.read_bytes() == config_before
