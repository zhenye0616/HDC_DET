import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import build_multi_geometry_bank
from hdc_det import paths
from hdc_det.asset_registry import ASSET_FIELDS
from hdc_det.bank_builder import SOURCE_MANIFEST_FIELDS
from hdc_det.hdc import Bank
from hdc_det.multi_geometry_builder import (
    RENDER_SET_FIELDS,
    build_candidate,
    load_render_set_manifest,
)
from hdc_det.render_provenance import POSE_CONVENTION


def _save_mask(path: Path, mask: np.ndarray) -> None:
    height, width = mask.shape
    side = max(64, height, width)
    canvas = np.zeros((side, side), dtype=bool)
    top = (side - height) // 2
    left = (side - width) // 2
    canvas[top:top + height, left:left + width] = mask
    rgba = np.zeros((*canvas.shape, 4), dtype=np.uint8)
    rgba[..., :3] = 255
    rgba[..., 3] = canvas.astype(np.uint8) * 255
    Image.fromarray(rgba, "RGBA").save(path)


def _shape(kind: str) -> np.ndarray:
    mask = np.zeros((32, 48), dtype=bool)
    if kind == "delta":
        for row in range(5, 27):
            half_width = max(2, (row - 3) // 2)
            mask[row, 24 - half_width:25 + half_width] = True
        mask[4:29, 22:27] = True
    elif kind == "cross":
        mask[5:28, 21:27] = True
        mask[13:19, 5:43] = True
    elif kind == "slender":
        mask[3:29, 22:26] = True
        mask[10:14, 12:36] = True
    else:
        raise ValueError(kind)
    return mask


def _render_dir(
    root: Path,
    name: str,
    masks: list[tuple[str, np.ndarray]],
) -> Path:
    directory = root / name
    directory.mkdir()
    # The smallest complete render_sweep grid contains the two pitch poles.
    # Pad one-view fixtures with an exact duplicate; the builder's within-mesh
    # dedupe removes it before bank construction.
    if len(masks) == 1:
        masks = [*masks, ("__provenance_pad.png", masks[0][1])]
    if len(masks) != 2:
        raise ValueError("test render fixtures require one or two masks")
    rows = []
    for (filename, mask), pitch in zip(masks, (-90, 90)):
        _save_mask(directory / filename, mask)
        rows.append({
            "filename": filename,
            "yaw_deg": 0,
            "pitch_deg": pitch,
            "roll_deg": 0,
        })
    with (directory / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["filename", "yaw_deg", "pitch_deg", "roll_deg"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return directory


def _bind_render_provenance(
    directory: Path,
    *,
    mesh_id: str,
    mesh_lineage: str,
    asset_id: str,
) -> None:
    manifest_path = directory / "manifest.csv"
    with manifest_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    model_path = directory / f"{mesh_id}.obj"
    model_path.write_bytes(f"{mesh_id}:{mesh_lineage}:{asset_id}".encode())
    model_sha256 = _sha256(model_path)
    manifest_fields = [
        "filename", "png_sha256", "yaw_deg", "pitch_deg", "roll_deg", "model_sha256",
        "align_x_deg", "align_y_deg", "align_z_deg", "mesh_id",
        "mesh_lineage", "asset_id", "pose_convention",
    ]
    for row in rows:
        row.update({
            "png_sha256": _sha256(directory / row["filename"]),
            "model_sha256": model_sha256,
            "align_x_deg": 0,
            "align_y_deg": 0,
            "align_z_deg": 0,
            "mesh_id": mesh_id,
            "mesh_lineage": mesh_lineage,
            "asset_id": asset_id,
            "pose_convention": POSE_CONVENTION,
        })
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_fields)
        writer.writeheader()
        writer.writerows(rows)

    config = {
        "schema_version": 2,
        "model_filename": f"{mesh_id}.obj",
        "model_sha256": model_sha256,
        "mesh_id": mesh_id,
        "mesh_lineage": mesh_lineage,
        "asset_id": asset_id,
        "alignment_deg": {"x": 0.0, "y": 0.0, "z": 0.0},
        "pose_convention": POSE_CONVENTION,
        "grid": {
            "yaw_step": 360.0,
            "pitch_step": 180.0,
            "roll_step": 360.0,
        },
        "resolution": 64,
        "render_count": 2,
        "blender_version": "test",
        "manifest_sha256": _sha256(manifest_path),
    }
    encoded = json.dumps(
        config, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()
    config["config_sha256"] = hashlib.sha256(encoded).hexdigest()
    (directory / "render_config.json").write_text(
        json.dumps(config, sort_keys=True), encoding="utf-8"
    )


def _write_render_sets(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RENDER_SET_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    assets_by_id: dict[str, dict[str, str | int]] = {}
    for row in rows:
        render_dir = Path(row["renders_dir"])
        config_path = render_dir / "render_config.json"
        if not config_path.is_file() or row["asset_id"] in assets_by_id:
            continue
        config = json.loads(config_path.read_text())
        model_path = render_dir / config["model_filename"]
        assets_by_id[row["asset_id"]] = {
            "schema_version": 1,
            "asset_id": row["asset_id"],
            "source_url": f"https://example.org/{row['asset_id']}",
            "source_type": "mesh",
            "license_id": "CC-BY-4.0",
            "license_status": "verified",
            "attribution": "Test fixture",
            "local_path": str(model_path.relative_to(path.parent)),
            "sha256": _sha256(model_path),
            "airframe_identity": "shahed_136",
            "role": "positive",
            "source_group": f"source-{row['asset_id']}",
            "mesh_lineage": row["mesh_lineage"],
            "review_status": "accepted",
            "identity_status": "confirmed",
            "redistributability_tier": "open_redistributable",
            "reviewer_id": "test",
            "reviewed_at": "2026-07-15T00:00:00Z",
            "notes": "Test-only audited mesh.",
        }
    with (path.parent / "assets.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ASSET_FIELDS)
        writer.writeheader()
        writer.writerows(assets_by_id.values())


def _render_row(directory: Path, mesh: str, lineage: str, **updates):
    row = {
        "renders_dir": str(directory),
        "mesh_id": mesh,
        "mesh_lineage": lineage,
        "asset_id": f"asset-{mesh}",
        "status": "approved",
        "accepted": "true",
    }
    row.update(updates)
    if (directory / "manifest.csv").is_file():
        _bind_render_provenance(
            directory,
            mesh_id=row["mesh_id"],
            mesh_lineage=row["mesh_lineage"],
            asset_id=row["asset_id"],
        )
    return row


def _candidate_paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    return (
        tmp_path / "candidate.npz",
        tmp_path / "candidate.memories.csv",
        tmp_path / "candidate.build.json",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_build_keeps_cross_lineage_duplicates_and_binds_artifacts(tmp_path):
    delta = _shape("delta")
    mesh_a = _render_dir(tmp_path, "mesh-a", [
        ("view.png", delta),
        ("duplicate.png", delta),
    ])
    mesh_b = _render_dir(tmp_path, "mesh-b", [("view.png", delta)])
    render_sets = tmp_path / "render_sets.csv"
    _write_render_sets(render_sets, [
        _render_row(mesh_a, "mesh-a", "lineage-a"),
        _render_row(mesh_b, "mesh-b", "lineage-b"),
    ])
    bank_path, sidecar_path, report_path = _candidate_paths(tmp_path)

    assert build_candidate(
        render_sets,
        out=bank_path,
        sidecar_out=sidecar_path,
        report_out=report_path,
    ) == (bank_path, sidecar_path, report_path)

    bank = Bank.load(bank_path)
    assert bank.representation == "exact_cosine"
    # The duplicate within mesh-a is an alias; the identical independent
    # mesh-b view remains a first-class consensus memory.
    assert bank.M.shape == (2, 64 * 64)
    assert list(bank.metadata["mesh_id"]) == ["mesh-a", "mesh-b"]
    assert list(bank.metadata["mesh_lineage"]) == [
        "lineage-a", "lineage-b",
    ]
    assert list(bank.metadata["asset_id"]) == [
        "asset-mesh-a", "asset-mesh-b",
    ]
    # Each two-pole fixture is an exact silhouette duplicate; both aliases
    # stay within their own lineage while the cross-lineage pair is retained.
    assert list(bank.metadata["alias_count"]) == [1, 1]
    assert set(bank.metadata["family"]) == {"render"}
    assert not any(bank.metadata["aug_mode"])
    assert all(len(str(value)) == 64 for value in bank.metadata["model_sha256"])
    assert all(
        str(value) == POSE_CONVENTION
        for value in bank.metadata["pose_convention"]
    )

    with sidecar_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["bank_sha256"] == _sha256(bank_path)
    assert rows[0]["include_aug"] == "false"
    assert rows[0]["mesh_lineage"] == "lineage-a"
    aliases = json.loads(rows[0]["aliases_json"])
    assert [alias["memory_id"] for alias in aliases] == [
        "render:mesh-a:duplicate"
    ]
    assert aliases[0]["mesh_lineage"] == "lineage-a"

    report = json.loads(report_path.read_text())
    assert report["consensus_ready"] is True
    assert report["independent_mesh_lineages"] == [
        "lineage-a", "lineage-b",
    ]
    assert report["memory_counts"] == {
        "by_family": {"render": 2},
        "by_mesh_lineage": {"lineage-a": 1, "lineage-b": 1},
        "render": 2,
        "reviewed_source": 0,
        "total": 2,
    }
    assert report["outputs"]["bank"]["sha256"] == _sha256(bank_path)
    assert report["outputs"]["sidecar"]["sha256"] == _sha256(sidecar_path)
    assert all(
        item["render_config_sha256"]
        for item in report["build_config"]["render_sets"]
    )
    config_hash = report["build_config_sha256"]
    assert set(bank.metadata["build_config_sha256"]) == {config_hash}
    assert {row["build_config_sha256"] for row in rows} == {config_hash}


def test_optional_reviewed_source_is_added_without_mesh_lineage(tmp_path):
    mesh_a = _render_dir(
        tmp_path, "mesh-a", [("delta.png", _shape("delta"))]
    )
    mesh_b = _render_dir(
        tmp_path, "mesh-b", [("cross.png", _shape("cross"))]
    )
    render_sets = tmp_path / "render_sets.csv"
    _write_render_sets(render_sets, [
        _render_row(mesh_a, "mesh-a", "lineage-a"),
        _render_row(mesh_b, "mesh-b", "lineage-b"),
    ])

    source_dir = tmp_path / "review"
    source_dir.mkdir()
    _save_mask(source_dir / "real.png", _shape("slender"))
    source_manifest = source_dir / "sources.csv"
    source_fields = list(SOURCE_MANIFEST_FIELDS) + [
        "yaw_deg", "pitch_deg", "roll_deg",
    ]
    source_row = {
        "mask_path": "real.png",
        "memory_id": "real:event-a:frame-1",
        "family": "real",
        "class_id": "Shahed-136",
        "variant": "shahed_136",
        "asset_id": "event-a-frame-1",
        "source_group": "event-a",
        "split": "bank",
        "mesh_id": "",
        "accepted": "true",
        "quality": "high",
        "pose_confidence": "unknown",
        "parent_id": "",
        "aug_mode": "",
        "intended_use": "memory_bank_candidate",
        "bank_inclusion_authorized": "true",
        "yaw_deg": "",
        "pitch_deg": "",
        "roll_deg": "",
    }
    with source_manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=source_fields)
        writer.writeheader()
        writer.writerow(source_row)

    asset_registry = tmp_path / "assets.csv"
    with asset_registry.open(newline="") as handle:
        asset_rows = list(csv.DictReader(handle))
    asset_rows.append({
        "schema_version": 1,
        "asset_id": "event-a-frame-1",
        "source_url": "https://example.org/event-a/frame-1",
        "source_type": "image",
        "license_id": "CC-BY-4.0",
        "license_status": "verified",
        "attribution": "Test fixture",
        "local_path": "review/real.png",
        "sha256": _sha256(source_dir / "real.png"),
        "airframe_identity": "shahed_136",
        "role": "positive",
        "source_group": "event-a",
        "mesh_lineage": "not_applicable",
        "review_status": "accepted",
        "identity_status": "confirmed",
        "redistributability_tier": "open_redistributable",
        "reviewer_id": "test",
        "reviewed_at": "2026-07-15T00:00:00Z",
        "notes": "Test-only reviewed source image.",
    })
    with asset_registry.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ASSET_FIELDS)
        writer.writeheader()
        writer.writerows(asset_rows)

    bank_path, sidecar_path, report_path = _candidate_paths(tmp_path)
    build_candidate(
        render_sets,
        source_manifest=source_manifest,
        out=bank_path,
        sidecar_out=sidecar_path,
        report_out=report_path,
    )
    bank = Bank.load(bank_path)
    assert list(bank.metadata["family"]) == ["render", "render", "real"]
    assert list(bank.metadata["mesh_lineage"]) == [
        "lineage-a", "lineage-b", "",
    ]
    assert str(bank.metadata["aug_mode"][2]) == ""
    report = json.loads(report_path.read_text())
    assert report["memory_counts"]["reviewed_source"] == 1
    assert report["inputs"]["source_manifest"]["sha256"] == _sha256(
        source_manifest
    )


def test_manifest_requires_two_independent_lineages(tmp_path):
    mesh_a = _render_dir(
        tmp_path, "mesh-a", [("a.png", _shape("delta"))]
    )
    mesh_b = _render_dir(
        tmp_path, "mesh-b", [("b.png", _shape("cross"))]
    )
    manifest = tmp_path / "sets.csv"
    _write_render_sets(manifest, [
        _render_row(mesh_a, "mesh-a", "same-lineage"),
        _render_row(mesh_b, "mesh-b", "same-lineage"),
    ])

    with pytest.raises(ValueError, match="at least 2.*mesh_lineages"):
        load_render_set_manifest(manifest)


def test_manifest_rejects_duplicate_mesh_and_lineage_ambiguity(tmp_path):
    mesh_a = _render_dir(
        tmp_path, "mesh-a", [("a.png", _shape("delta"))]
    )
    mesh_b = _render_dir(
        tmp_path, "mesh-b", [("b.png", _shape("cross"))]
    )

    duplicate_mesh = tmp_path / "duplicate_mesh.csv"
    _write_render_sets(duplicate_mesh, [
        _render_row(mesh_a, "mesh-a", "lineage-a"),
        _render_row(mesh_b, "MESH-A", "lineage-b"),
    ])
    with pytest.raises(ValueError, match="duplicate mesh_id"):
        load_render_set_manifest(duplicate_mesh)

    ambiguous_asset = tmp_path / "ambiguous_asset.csv"
    _write_render_sets(ambiguous_asset, [
        _render_row(
            mesh_a, "mesh-a", "lineage-a", asset_id="same-asset"
        ),
        _render_row(
            mesh_b, "mesh-b", "lineage-b", asset_id="same-asset"
        ),
    ])
    with pytest.raises(ValueError, match="multiple mesh lineages"):
        load_render_set_manifest(ambiguous_asset)


def test_manifest_missing_render_manifest_and_acceptance_fail_closed(tmp_path):
    valid = _render_dir(
        tmp_path, "valid", [("a.png", _shape("delta"))]
    )
    missing = tmp_path / "missing"
    missing.mkdir()
    manifest = tmp_path / "sets.csv"
    _write_render_sets(manifest, [
        _render_row(valid, "mesh-a", "lineage-a"),
        _render_row(missing, "mesh-b", "lineage-b"),
    ])
    with pytest.raises(FileNotFoundError, match="render manifest not found"):
        load_render_set_manifest(manifest)

    invalid_bool = tmp_path / "invalid_bool.csv"
    _write_render_sets(invalid_bool, [
        _render_row(valid, "mesh-a", "lineage-a", accepted="maybe"),
    ])
    with pytest.raises(ValueError, match="explicit true/false"):
        load_render_set_manifest(invalid_bool)


def test_manifest_requires_provenance_bound_render_config(tmp_path):
    mesh_a = _render_dir(
        tmp_path, "mesh-a", [("a.png", _shape("delta"))]
    )
    mesh_b = _render_dir(
        tmp_path, "mesh-b", [("b.png", _shape("cross"))]
    )
    rows = [
        _render_row(mesh_a, "mesh-a", "lineage-a"),
        _render_row(mesh_b, "mesh-b", "lineage-b"),
    ]
    (mesh_b / "render_config.json").unlink()
    manifest = tmp_path / "sets.csv"
    _write_render_sets(manifest, rows)

    with pytest.raises(FileNotFoundError, match="render config not found"):
        load_render_set_manifest(manifest)


def test_manifest_rejects_explicit_degraded_render_rows(tmp_path):
    mesh_a = _render_dir(
        tmp_path, "mesh-a", [("a.png", _shape("delta"))]
    )
    mesh_b = _render_dir(
        tmp_path, "mesh-b", [("b.png", _shape("cross"))]
    )
    rows = [
        _render_row(mesh_a, "mesh-a", "lineage-a"),
        _render_row(mesh_b, "mesh-b", "lineage-b"),
    ]
    manifest_path = mesh_b / "manifest.csv"
    with manifest_path.open(newline="") as handle:
        render_rows = list(csv.DictReader(handle))
        fields = [*render_rows[0], "aug_mode"]
    for row in render_rows:
        row["aug_mode"] = "blur"
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(render_rows)
    ledger = tmp_path / "sets.csv"
    _write_render_sets(ledger, rows)

    with pytest.raises(ValueError, match="augmentation is forbidden"):
        load_render_set_manifest(ledger)


def test_builder_refuses_live_bank_and_existing_outputs(tmp_path):
    mesh_a = _render_dir(
        tmp_path, "mesh-a", [("a.png", _shape("delta"))]
    )
    mesh_b = _render_dir(
        tmp_path, "mesh-b", [("b.png", _shape("cross"))]
    )
    manifest = tmp_path / "sets.csv"
    _write_render_sets(manifest, [
        _render_row(mesh_a, "mesh-a", "lineage-a"),
        _render_row(mesh_b, "mesh-b", "lineage-b"),
    ])
    _bank, sidecar, report = _candidate_paths(tmp_path)
    with pytest.raises(ValueError, match="refuses to write the live"):
        build_candidate(
            manifest,
            out=paths.BANK_PATH,
            sidecar_out=sidecar,
            report_out=report,
        )

    bank, sidecar, report = _candidate_paths(tmp_path)
    bank.write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        build_candidate(
            manifest,
            out=bank,
            sidecar_out=sidecar,
            report_out=report,
        )
    assert bank.read_bytes() == b"existing"


def test_cli_requires_explicit_outputs_and_builds(tmp_path):
    with pytest.raises(SystemExit):
        build_multi_geometry_bank.main([])

    mesh_a = _render_dir(
        tmp_path, "mesh-a", [("a.png", _shape("delta"))]
    )
    mesh_b = _render_dir(
        tmp_path, "mesh-b", [("b.png", _shape("cross"))]
    )
    manifest = tmp_path / "sets.csv"
    _write_render_sets(manifest, [
        _render_row(mesh_a, "mesh-a", "lineage-a"),
        _render_row(mesh_b, "mesh-b", "lineage-b"),
    ])
    bank, sidecar, report = _candidate_paths(tmp_path)
    assert build_multi_geometry_bank.main([
        "--render-sets", str(manifest),
        "--asset-registry", str(tmp_path / "assets.csv"),
        "--out", str(bank),
        "--sidecar-out", str(sidecar),
        "--report-out", str(report),
    ]) == 0
    assert bank.is_file() and sidecar.is_file() and report.is_file()
