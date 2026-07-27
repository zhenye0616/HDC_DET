import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import descriptor_ablation as descriptor_cli
from hdc_det import paths
from hdc_det.asset_registry import ASSET_FIELDS, sha256_file
from hdc_det.bank_builder import SOURCE_MANIFEST_FIELDS
from hdc_det.consensus import ConsensusConfig
from hdc_det.descriptor_ablation import (
    METADATA_FIELDS,
    RENDER_SET_FIELDS,
    build_descriptor_candidate,
    evaluate_descriptor_candidate,
    load_descriptor_artifact,
)
from hdc_det.descriptor_weight_sweep import (
    GroupWeights,
    _leave_one_group_out,
    deterministic_weight_grid,
    run_weight_sweep,
)
from hdc_det.render_provenance import MANIFEST_FIELDS, POSE_CONVENTION
from hdc_det.shape_descriptor import DescriptorConfig, describe_mask


def _save_mask(path: Path, mask: np.ndarray) -> None:
    height, width = mask.shape
    side = max(64, height, width)
    canvas = np.zeros((side, side), dtype=bool)
    top = (side - height) // 2
    left = (side - width) // 2
    canvas[top:top + height, left:left + width] = mask
    image = np.zeros((*canvas.shape, 4), dtype=np.uint8)
    image[..., :3] = 255
    image[..., 3] = canvas.astype(np.uint8) * 255
    Image.fromarray(image, "RGBA").save(path)


def _shape(kind: str) -> np.ndarray:
    mask = np.zeros((48, 64), dtype=bool)
    if kind.startswith("delta"):
        for y in range(8, 42):
            width = max(2, (y - 4) // 2)
            mask[y, 32 - width:33 + width] = True
        mask[6:44, 30:35] = True
        if kind == "delta-wide":
            mask[25:31, 8:57] = True
        elif kind == "delta-tail":
            mask[36:43, 19:46] = True
    elif kind == "cross":
        mask[5:44, 29:35] = True
        mask[20:27, 7:58] = True
    else:
        raise ValueError(kind)
    return mask


def _render_dir(
    root: Path,
    name: str,
    entries: list[tuple[str, np.ndarray]],
    *,
    augmented: bool = False,
    mesh_id: str | None = None,
    lineage: str | None = None,
) -> Path:
    directory = root / name
    directory.mkdir()
    mesh_id = mesh_id or name
    lineage = lineage or name.replace("mesh-", "lineage-")
    asset_id = f"asset-{mesh_id}"
    if len(entries) == 1:
        entries = [entries[0], ("duplicate.png", entries[0][1])]
    assert len(entries) == 2
    model_path = directory / f"{name}.stl"
    model_path.write_bytes(name.encode())
    model_hash = sha256_file(model_path)
    fields = sorted(MANIFEST_FIELDS)
    if augmented:
        fields.append("aug_mode")
    rows = []
    for index, (filename, mask) in enumerate(entries):
        _save_mask(directory / filename, mask)
        row = {
            "filename": filename,
            "png_sha256": sha256_file(directory / filename),
            "yaw_deg": 0,
            "pitch_deg": (-90, 90)[index],
            "roll_deg": 0,
            "model_sha256": model_hash,
            "align_x_deg": 90,
            "align_y_deg": 0,
            "align_z_deg": 0,
            "mesh_id": mesh_id,
            "mesh_lineage": lineage,
            "asset_id": asset_id,
            "pose_convention": POSE_CONVENTION,
        }
        if augmented:
            row["aug_mode"] = "blur"
        rows.append(row)
    with (directory / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    config = {
        "schema_version": 2,
        "model_filename": f"{name}.stl",
        "model_sha256": model_hash,
        "mesh_id": mesh_id,
        "mesh_lineage": lineage,
        "asset_id": asset_id,
        "alignment_deg": {"x": 90.0, "y": 0.0, "z": 0.0},
        "pose_convention": POSE_CONVENTION,
        "grid": {
            "yaw_step": 360.0,
            "pitch_step": 180.0,
            "roll_step": 360.0,
        },
        "resolution": 64,
        "render_count": 2,
        "blender_version": "test",
        "manifest_sha256": sha256_file(directory / "manifest.csv"),
    }
    config["config_sha256"] = hashlib.sha256(json.dumps(
        config, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()).hexdigest()
    (directory / "render_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n"
    )
    return directory


def _render_set_row(directory: Path, mesh_id: str, lineage: str) -> dict[str, str]:
    return {
        "renders_dir": str(directory),
        "mesh_id": mesh_id,
        "mesh_lineage": lineage,
        "asset_id": f"asset-{mesh_id}",
        "status": "approved",
        "accepted": "true",
    }


def _write_render_sets(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RENDER_SET_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    asset_rows = []
    for row in rows:
        config = json.loads(
            (Path(row["renders_dir"]) / "render_config.json").read_text()
        )
        model_path = Path(row["renders_dir"]) / config["model_filename"]
        asset_rows.append({
            "schema_version": 1,
            "asset_id": row["asset_id"],
            "source_url": f"https://example.org/{row['asset_id']}",
            "source_type": "mesh",
            "license_id": "CC-BY-4.0",
            "license_status": "verified",
            "attribution": "Test fixture",
            "local_path": str(model_path.relative_to(path.parent)),
            "sha256": sha256_file(model_path),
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
        })
    with (path.parent / "assets.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ASSET_FIELDS)
        writer.writeheader()
        writer.writerows(asset_rows)


def _outputs(root: Path) -> tuple[Path, Path, Path]:
    return root / "boundary.npz", root / "boundary.csv", root / "boundary.json"


def _rewrite_artifact(path: Path, mutate) -> None:
    with np.load(path, allow_pickle=False) as stored:
        payload = {key: np.array(stored[key], copy=True) for key in stored.files}
    mutate(payload)
    with path.open("wb") as handle:
        np.savez_compressed(handle, **payload)


def _canonical_metadata_hash(payload: dict[str, np.ndarray]) -> str:
    canonical = {}
    for field in METADATA_FIELDS:
        values = payload[f"metadata__{field}"].tolist()
        canonical[field] = (
            [int(value) for value in values]
            if field == "alias_count"
            else [str(value) for value in values]
        )
    encoded = json.dumps(
        canonical, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _build_two_lineages(tmp_path: Path) -> Path:
    mesh_a = _render_dir(tmp_path, "mesh-a", [
        ("a0.png", _shape("delta")),
        ("a1.png", _shape("delta-wide")),
    ])
    mesh_b = _render_dir(tmp_path, "mesh-b", [
        ("b0.png", _shape("delta")),
        ("b1.png", _shape("delta-tail")),
    ])
    ledger = tmp_path / "render_sets.csv"
    _write_render_sets(ledger, [
        _render_set_row(mesh_a, "mesh-a", "lineage-a"),
        _render_set_row(mesh_b, "mesh-b", "lineage-b"),
    ])
    artifact, sidecar, report = _outputs(tmp_path)
    build_descriptor_candidate(
        ledger,
        artifact_out=artifact,
        sidecar_out=sidecar,
        report_out=report,
    )
    return artifact


def test_build_is_non_runtime_cross_lineage_and_hash_bound(tmp_path):
    artifact_path = _build_two_lineages(tmp_path)
    artifact = load_descriptor_artifact(artifact_path)

    assert artifact.config["artifact_type"].endswith("descriptor_ablation")
    assert artifact.config["consensus_capable"] is True
    assert artifact.config["schema_version"] == 2
    assert len(artifact.config["descriptor_matrix_sha256"]) == 64
    assert len(artifact.config["pose_matrix_sha256"]) == 64
    assert len(artifact.config["metadata_sha256"]) == 64
    assert artifact.descriptors.shape[1] == 4 * 64 * 64
    assert set(artifact.metadata["mesh_lineage"]) == {
        "lineage-a", "lineage-b"
    }
    # Identical masks from independent lineages are intentionally retained.
    assert artifact.descriptors.shape[0] == 4
    report = json.loads((tmp_path / "boundary.json").read_text())
    assert report["memory_counts"]["negative"] == 0
    assert report["memory_counts"]["augmented"] == 0
    assert report["self_verification"]["live_bank_untouched"] is True


@pytest.mark.parametrize("target", ["poses", "metadata", "descriptor_row"])
def test_artifact_loader_rejects_tampered_bound_content(tmp_path, target):
    artifact_path = _build_two_lineages(tmp_path)

    def mutate(payload):
        config = json.loads(str(payload["config_json"].item()))
        if target == "poses":
            payload["poses"][0, 0] += np.float32(1.0)
        elif target == "metadata":
            payload["metadata__source_group"][0] = "render:spoof"
        else:
            payload["descriptors"][0] = np.roll(payload["descriptors"][0], 1)
            config["descriptor_matrix_sha256"] = hashlib.sha256(
                payload["descriptors"].astype("<f4", copy=False).tobytes()
            ).hexdigest()
        payload["config_json"] = np.asarray(
            json.dumps(config, sort_keys=True, separators=(",", ":")),
            dtype=np.str_,
        )

    _rewrite_artifact(artifact_path, mutate)
    expected = {
        "poses": "pose matrix hash mismatch",
        "metadata": "metadata hash mismatch",
        "descriptor_row": "descriptor row 0 hash mismatch",
    }[target]
    with pytest.raises(ValueError, match=expected):
        load_descriptor_artifact(artifact_path)


def test_legacy_schema_is_preserved_but_not_trusted(tmp_path):
    artifact_path = _build_two_lineages(tmp_path)

    def mutate(payload):
        config = json.loads(str(payload["config_json"].item()))
        config["schema_version"] = 1
        config.pop("pose_matrix_sha256")
        config.pop("metadata_sha256")
        config.pop("metadata_hash_version")
        payload["config_json"] = np.asarray(json.dumps(config), dtype=np.str_)

    _rewrite_artifact(artifact_path, mutate)
    with pytest.raises(ValueError, match="preserve it as history and rebuild"):
        load_descriptor_artifact(artifact_path)


def test_build_refuses_live_bank_and_never_overwrites(tmp_path, monkeypatch):
    renders = _render_dir(tmp_path, "mesh", [("view.png", _shape("delta"))])
    ledger = tmp_path / "render_sets.csv"
    _write_render_sets(ledger, [_render_set_row(renders, "mesh", "lineage")])
    live = tmp_path / "data" / "bank.npz"
    monkeypatch.setattr(paths, "BANK_PATH", str(live))

    with pytest.raises(ValueError, match="live bank"):
        build_descriptor_candidate(
            ledger,
            artifact_out=live,
            sidecar_out=tmp_path / "sidecar.csv",
            report_out=tmp_path / "report.json",
        )

    artifact, sidecar, report = _outputs(tmp_path)
    artifact.write_bytes(b"owned")
    with pytest.raises(FileExistsError, match="never overwrites"):
        build_descriptor_candidate(
            ledger,
            artifact_out=artifact,
            sidecar_out=sidecar,
            report_out=report,
        )
    assert artifact.read_bytes() == b"owned"


def test_build_refuses_augmented_render_and_negative_source(tmp_path):
    augmented = _render_dir(
        tmp_path, "augmented", [("view.png", _shape("delta"))],
        augmented=True, mesh_id="mesh", lineage="lineage",
    )
    ledger = tmp_path / "render_sets_aug.csv"
    _write_render_sets(ledger, [_render_set_row(augmented, "mesh", "lineage")])
    with pytest.raises(ValueError, match="augmentation is forbidden"):
        build_descriptor_candidate(
            ledger,
            artifact_out=tmp_path / "aug.npz",
            sidecar_out=tmp_path / "aug.csv",
            report_out=tmp_path / "aug.json",
        )

    clean = _render_dir(
        tmp_path, "clean", [("view.png", _shape("delta"))],
        mesh_id="mesh", lineage="lineage",
    )
    clean_ledger = tmp_path / "render_sets_clean.csv"
    _write_render_sets(clean_ledger, [_render_set_row(clean, "mesh", "lineage")])
    source_mask = tmp_path / "negative.png"
    _save_mask(source_mask, _shape("cross"))
    source_manifest = tmp_path / "sources.csv"
    fields = [*SOURCE_MANIFEST_FIELDS, "label"]
    row = {field: "" for field in fields}
    row.update({
        "mask_path": str(source_mask),
        "memory_id": "negative-as-memory",
        "family": "real",
        "class_id": "shahed_136",
        "variant": "wrong",
        "asset_id": "negative",
        "source_group": "negative-group",
        "split": "bank",
        "accepted": "true",
        "quality": "clean",
        "pose_confidence": "unknown",
        "label": "confuser",
    })
    with source_manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)
    with pytest.raises(ValueError, match="negative samples cannot be memories"):
        build_descriptor_candidate(
            clean_ledger,
            artifact_out=tmp_path / "negative.npz",
            sidecar_out=tmp_path / "negative.csv",
            report_out=tmp_path / "negative.json",
            source_manifest=source_manifest,
        )


def test_evaluate_emits_max_and_consensus_diagnostics(tmp_path, monkeypatch):
    artifact_path = _build_two_lineages(tmp_path)
    corpus = tmp_path / "frozen"
    (corpus / "masks").mkdir(parents=True)
    _save_mask(corpus / "masks" / "positive.png", _shape("delta"))
    _save_mask(corpus / "masks" / "confuser.png", _shape("cross"))
    rows = [
        {
            "sample_id": "positive", "mask_path": "masks/positive.png",
            "mask_sha256": "0" * 64, "clip_id": "positive-clip",
            "source_id": "positive-source", "source_group": "heldout-positive",
            "label": "pos", "split": "test", "domain": "real",
            "negative_kind": "", "object_class": "", "junk_type": "",
        },
        {
            "sample_id": "confuser", "mask_path": "masks/confuser.png",
            "mask_sha256": "1" * 64, "clip_id": "confuser-clip",
            "source_id": "confuser-source", "source_group": "heldout-confuser",
            "label": "confuser", "split": "test", "domain": "real",
            "negative_kind": "object_confuser", "object_class": "aircraft",
            "junk_type": "",
        },
    ]
    with (corpus / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(
        "hdc_det.descriptor_ablation.verify_frozen_corpus",
        lambda _root: {"freeze_id": "test", "verified": True},
    )
    report_path = tmp_path / "evaluation.json"
    query_path = tmp_path / "queries.csv"
    evaluate_descriptor_candidate(
        artifact_path,
        corpus,
        report_out=report_path,
        queries_out=query_path,
        consensus_config=ConsensusConfig(
            top_k=4,
            pose_radius_deg=180,
            pose_support_k=2,
            min_pose_support=2,
            min_lineages=2,
        ),
    )
    report = json.loads(report_path.read_text())
    summary = report["population"]["all"]
    assert summary["max"]["count"] == 2
    assert summary["max"]["auc"] is not None
    assert summary["consensus_diagnostics"]["available_count"] >= 1
    assert report["leakage_check"]["status"] == "passed"
    with query_path.open(newline="") as handle:
        queries = list(csv.DictReader(handle))
    assert len(queries) == 2
    assert {row["label"] for row in queries} == {"pos", "confuser"}
    assert all(row["max_score"] for row in queries)


@pytest.mark.parametrize(
    ("memory_group", "corpus_group", "expected"),
    [
        ("render:spoof", "render:spoof", "source_group overlap"),
        ("Event_A", "event_a", "source_group overlap"),
        ("", "heldout", "non-render descriptor memory"),
    ],
)
def test_leakage_exemption_uses_bound_family_not_group_prefix(
    tmp_path, monkeypatch, memory_group, corpus_group, expected
):
    artifact_path = _build_two_lineages(tmp_path)

    def mutate(payload):
        payload["metadata__family"][0] = "real"
        payload["metadata__source_group"][0] = memory_group
        config = json.loads(str(payload["config_json"].item()))
        config["metadata_sha256"] = _canonical_metadata_hash(payload)
        payload["config_json"] = np.asarray(
            json.dumps(config, sort_keys=True, separators=(",", ":")),
            dtype=np.str_,
        )

    _rewrite_artifact(artifact_path, mutate)

    corpus = tmp_path / "frozen-leakage"
    corpus.mkdir()
    row = {
        "sample_id": "heldout", "mask_path": "unused.png",
        "mask_sha256": "0" * 64, "clip_id": "heldout-clip",
        "source_id": "heldout-source",
        "source_group": corpus_group,
        "label": "pos", "split": "test", "domain": "real",
        "negative_kind": "", "object_class": "", "junk_type": "",
    }
    with (corpus / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    monkeypatch.setattr(
        "hdc_det.descriptor_ablation.verify_frozen_corpus",
        lambda _root: {"freeze_id": "test", "verified": True},
    )
    monkeypatch.setattr(
        "hdc_det.descriptor_weight_sweep.verify_frozen_corpus",
        lambda _root: {
            "freeze_id": "test", "verified": True,
            "mask_set_sha256": "a" * 64,
        },
    )

    with pytest.raises(ValueError, match=expected):
        evaluate_descriptor_candidate(
            artifact_path,
            corpus,
            report_out=tmp_path / "leakage.json",
            queries_out=tmp_path / "leakage.csv",
        )
    with pytest.raises(ValueError, match=expected):
        run_weight_sweep(
            artifact_path,
            corpus,
            cache_out=tmp_path / "leakage-groups.npz",
            report_out=tmp_path / "leakage-weights.json",
            predictions_out=tmp_path / "leakage-oof.csv",
        )


def test_cli_requires_every_output():
    parser = descriptor_cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["build", "--render-sets", "sets.csv"])
    with pytest.raises(SystemExit):
        parser.parse_args([
            "evaluate", "--artifact", "candidate.npz",
            "--frozen-corpus", "frozen",
        ])
    with pytest.raises(SystemExit):
        parser.parse_args([
            "weights", "--artifact", "candidate.npz",
            "--frozen-corpus", "frozen",
        ])


def test_weight_grid_is_compact_deterministic_and_has_controls():
    default = GroupWeights(0.5, 0.4, 0.1)
    first = deterministic_weight_grid(0.25, include=(default,))
    second = deterministic_weight_grid(0.25, include=(default,))

    assert first == second
    assert len(first) == 16  # 15 quarter-simplex points plus the default.
    assert GroupWeights(0.0, 0.0, 1.0) in first
    assert default in first
    assert all(np.isclose(sum(weight.as_dict().values()), 1.0) for weight in first)


def test_weight_sweep_folds_case_variants_as_one_source_group():
    rows = [
        {"source_group": "Event_A", "label": "pos", "quality_qualified": True},
        {"source_group": "event_a", "label": "confuser", "quality_qualified": True},
        {"source_group": "Event_B", "label": "pos", "quality_qualified": True},
        {"source_group": "event_b", "label": "confuser", "quality_qualified": True},
        {"source_group": "Event_C", "label": "pos", "quality_qualified": True},
        {"source_group": "event_c", "label": "confuser", "quality_qualified": True},
    ]
    scores = np.asarray([[0.9, 0.1, 0.8, 0.2, 0.7, 0.3]], dtype=np.float32)
    summary, predictions = _leave_one_group_out(
        rows, scores, (GroupWeights(0.0, 0.0, 1.0),)
    )

    assert summary["fold_count"] == 3
    assert {fold["heldout_source_group"] for fold in summary["folds"]} == {
        "event_a", "event_b", "event_c",
    }
    assert all(fold["heldout_count"] == 2 for fold in summary["folds"])
    assert len(predictions) == 6


def test_weight_sweep_reports_fill_control_and_group_heldout_predictions(
    tmp_path, monkeypatch
):
    artifact_path = _build_two_lineages(tmp_path)
    corpus = tmp_path / "frozen-weights"
    (corpus / "masks").mkdir(parents=True)
    masks = [
        ("positive-a", "positive-group-a", "pos", _shape("delta")),
        ("positive-b", "positive-group-b", "pos", _shape("delta-tail")),
        ("negative-a", "negative-group-a", "confuser", _shape("cross")),
        ("negative-b", "negative-group-b", "confuser", np.rot90(_shape("cross"))),
    ]
    rows = []
    for index, (sample, group, label, mask) in enumerate(masks):
        relative = f"masks/{sample}.png"
        _save_mask(corpus / relative, mask)
        rows.append({
            "sample_id": sample,
            "mask_path": relative,
            "mask_sha256": f"{index:x}" * 64,
            "clip_id": f"clip-{sample}",
            "source_id": f"source-{sample}",
            "source_group": group,
            "label": label,
            "split": "test",
            "domain": "real",
            "negative_kind": "" if label == "pos" else "object_confuser",
            "object_class": "" if label == "pos" else "aircraft",
            "junk_type": "",
        })
    with (corpus / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for filename in ("freeze.json", "sources.csv", "selection_policy.json"):
        (corpus / filename).write_text(f"fixture {filename}\n")
    monkeypatch.setattr(
        "hdc_det.descriptor_weight_sweep.verify_frozen_corpus",
        lambda _root: {
            "freeze_id": "weight-test",
            "verified": True,
            "mask_set_sha256": "a" * 64,
        },
    )

    cache = tmp_path / "groups.npz"
    report_path = tmp_path / "weights.json"
    predictions_path = tmp_path / "weights.oof.csv"
    run_weight_sweep(
        artifact_path,
        corpus,
        cache_out=cache,
        report_out=report_path,
        predictions_out=predictions_path,
        grid_step=0.25,
        batch_size=2,
    )

    report = json.loads(report_path.read_text())
    assert report["diagnostic_only"] is True
    assert report["promotion"]["performed"] is False
    fill = report["controls"]["fill_only"]
    assert fill["weights"] == {"distance": 0.0, "orientation": 0.0, "fill": 1.0}
    assert "auc" in fill["quality_qualified"]
    assert "recall_at_5pct_fpr" in fill["quality_qualified"]
    assert report["leave_one_source_group_out"]["fold_count"] == 4
    oof = report["leave_one_source_group_out"]
    assert "qualified_oof_auc" not in oof
    assert oof["pooled_raw_score_auc_diagnostic"]["deployable"] is False
    assert oof["pooled_raw_score_auc_diagnostic"][
        "scores_comparable_across_folds"
    ] is False
    assert all(
        "heldout_selected_scorer_ranking" in fold
        for fold in oof["folds"]
    )
    assert report["inputs"]["descriptor_artifact"]["render_sweep_bindings"]
    assert report["inputs"]["descriptor_artifact"]["pose_matrix_sha256"]
    assert report["inputs"]["descriptor_artifact"]["metadata_sha256"]

    with predictions_path.open(newline="") as handle:
        predictions = list(csv.DictReader(handle))
    assert len(predictions) == 4
    for prediction in predictions:
        train_groups = json.loads(prediction["train_source_groups_json"])
        assert prediction["source_group"] not in train_groups
        assert prediction["selected_weight_id"]

    with np.load(cache, allow_pickle=False) as payload:
        distance = payload["distance_similarity"]
        orientation = payload["orientation_similarity"]
        fill_similarity = payload["fill_similarity"]
        assert distance.shape == orientation.shape == fill_similarity.shape == (4, 4)
        # The default weighted group sum must reproduce direct descriptor cosine.
        combined = 0.5 * distance[0] + 0.4 * orientation[0] + 0.1 * fill_similarity[0]
    artifact = load_descriptor_artifact(artifact_path)
    query = describe_mask(_shape("delta"), DescriptorConfig())
    assert query is not None
    assert np.max(combined) == pytest.approx(
        float(np.max(artifact.descriptors @ query)), abs=2e-5
    )
