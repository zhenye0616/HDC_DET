import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hdc_det.hdc import Bank
import build_bank


SOURCE_COLUMNS = list(build_bank.SOURCE_MANIFEST_FIELDS) + [
    "yaw_deg", "pitch_deg", "roll_deg",
]


def _save_mask(path: Path, mask: np.ndarray) -> None:
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    rgba[..., :3] = 255
    rgba[..., 3] = mask.astype(np.uint8) * 255
    Image.fromarray(rgba, "RGBA").save(path)


def _render_fixture(tmp_path: Path) -> tuple[Path, np.ndarray, np.ndarray]:
    root = tmp_path / "renders"
    root.mkdir()
    vertical = np.zeros((32, 48), dtype=bool)
    vertical[4:28, 20:28] = True
    vertical[12:20, 10:38] = True
    horizontal = np.zeros((32, 48), dtype=bool)
    horizontal[13:19, 3:45] = True
    horizontal[7:25, 21:27] = True
    _save_mask(root / "front.png", vertical)
    _save_mask(root / "side.png", horizontal)
    with (root / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filename", "yaw_deg", "pitch_deg", "roll_deg"]
        )
        writer.writeheader()
        writer.writerow({
            "filename": "front.png", "yaw_deg": 0,
            "pitch_deg": -90, "roll_deg": 0,
        })
        writer.writerow({
            "filename": "side.png", "yaw_deg": 90,
            "pitch_deg": 0, "roll_deg": 0,
        })
    return root, vertical, horizontal


def _source_row(**updates):
    row = {
        "mask_path": "masks/real.png",
        "memory_id": "real:photo-a",
        "family": "real",
        "class_id": "Shahed-136",
        "variant": "shahed_136",
        "asset_id": "photo-a",
        "source_group": "independent_photo_a",
        "split": "bank",
        "mesh_id": "",
        "accepted": "true",
        "quality": "high",
        "pose_confidence": "unknown",
        "parent_id": "",
        "aug_mode": "",
        "intended_use": "memory_bank_candidate",
        "bank_inclusion_authorized": "true",
        "evidence_run_path": "",
        "evidence_run_sha256": "",
        "evidence_manifest_path": "",
        "evidence_manifest_sha256": "",
        "evidence_record_id": "",
        "evidence_mask_sha256": "",
        "evidence_review_status": "",
        "yaw_deg": "",
        "pitch_deg": "",
        "roll_deg": "",
    }
    row.update(updates)
    return row


def _write_source_manifest(path: Path, rows) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SOURCE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _bind_ablation_row(
    source_dir: Path,
    row: dict[str, str],
    *,
    review_status: str = "accepted_offline_ablation",
    run_bank_authorized: bool = False,
) -> None:
    record_id = "staging:reviewed-real"
    mask_path = source_dir / row["mask_path"]
    mask_sha256 = hashlib.sha256(mask_path.read_bytes()).hexdigest()
    evidence_manifest = source_dir / "manifest.csv"
    with evidence_manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "segmentation_id", "asset_id", "source_group", "mask_path",
                "mask_sha256", "review_status",
                "bank_inclusion_authorized",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "segmentation_id": record_id,
            "asset_id": row["asset_id"],
            "source_group": row["source_group"],
            "mask_path": row["mask_path"],
            "mask_sha256": mask_sha256,
            "review_status": review_status,
            "bank_inclusion_authorized": "false",
        })
    manifest_sha256 = hashlib.sha256(evidence_manifest.read_bytes()).hexdigest()
    run_path = source_dir / "run.json"
    run_path.write_text(json.dumps({
        "schema_version": 1,
        "purpose": "reviewed_technical_drawing_ablation_bundle",
        "bank_inclusion_authorized": run_bank_authorized,
        "source_integrity_verified": True,
        "manifest_sha256": manifest_sha256,
    }))
    row.update({
        "parent_id": record_id,
        "intended_use": "offline_descriptor_ablation_only",
        "bank_inclusion_authorized": "false",
        "evidence_run_path": "run.json",
        "evidence_run_sha256": hashlib.sha256(run_path.read_bytes()).hexdigest(),
        "evidence_manifest_path": "manifest.csv",
        "evidence_manifest_sha256": manifest_sha256,
        "evidence_record_id": record_id,
        "evidence_mask_sha256": mask_sha256,
        "evidence_review_status": review_status,
    })


def _build_args(render_dir: Path, out: Path, *extra: str) -> list[str]:
    return [
        "--renders-dir", str(render_dir),
        "--mesh-id", "mesh-a",
        "--out", str(out),
        *extra,
    ]


def test_clean_exact_bank_filters_sources_and_preserves_dedupe_aliases(tmp_path):
    render_dir, vertical, horizontal = _render_fixture(tmp_path)
    source_dir = tmp_path / "review"
    (source_dir / "masks").mkdir(parents=True)
    _save_mask(source_dir / "masks" / "real.png", vertical)
    _save_mask(source_dir / "masks" / "drawing.png", horizontal)
    source_manifest = source_dir / "sources.csv"
    _write_source_manifest(source_manifest, [
        _source_row(),
        _source_row(
            mask_path="masks/drawing.png",
            memory_id="drawing:eval-only",
            family="drawing",
            asset_id="drawing-eval",
            source_group="drawing_eval",
            split="eval",
        ),
        _source_row(
            mask_path="does-not-need-to-exist.png",
            memory_id="real:rejected",
            accepted="false",
            source_group="rejected_group",
        ),
        _source_row(
            mask_path="also-does-not-need-to-exist.png",
            memory_id="real:shahed238",
            class_id="shahed_238",
            source_group="wrong_airframe",
        ),
    ])

    out = tmp_path / "clean.npz"
    sidecar = tmp_path / "clean.csv"
    assert build_bank.main(_build_args(
        render_dir,
        out,
        "--clean",
        "--representation", "exact_cosine",
        "--source-manifest", str(source_manifest),
        "--manifest-out", str(sidecar),
    )) == 0

    bank = Bank.load(out)
    assert bank.representation == "exact_cosine"
    assert bank.encoder is None
    assert bank.M.shape == (2, 64 * 64)
    assert list(bank.metadata["family"]) == ["render", "render"]
    assert list(bank.metadata["alias_count"]) == [1, 0]
    alias_groups = json.loads(str(bank.metadata["alias_source_groups"][0]))
    assert alias_groups == ["independent_photo_a"]

    with sidecar.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(row["index"]) for row in rows] == [0, 1]
    assert all(row["representation"] == "exact_cosine" for row in rows)
    assert not any(row["family"] == "render_aug" for row in rows)
    assert rows[0]["source_group"] == "render:mesh-a"
    assert rows[0]["mesh_id"] == "mesh-a"
    aliases = json.loads(rows[0]["aliases_json"])
    assert [alias["memory_id"] for alias in aliases] == ["real:photo-a"]
    assert aliases[0]["source_group"] == "independent_photo_a"
    assert aliases[0]["bank_inclusion_authorized"] == "true"
    assert aliases[0]["intended_use"] == "memory_bank_candidate"
    assert aliases[0]["pose_source"] == "exact_render_cosine"
    assert float(aliases[0]["yaw_deg"]) == 0.0
    assert rows[0]["source_file_sha256"] == hashlib.sha256(
        (render_dir / "front.png").read_bytes()
    ).hexdigest()
    assert rows[0]["bank_sha256"] == hashlib.sha256(
        out.read_bytes()
    ).hexdigest()
    assert rows[0]["build_config_sha256"]
    assert rows[0]["source_manifest_sha256"] == hashlib.sha256(
        source_manifest.read_bytes()
    ).hexdigest()


def test_source_manifest_included_row_requires_complete_provenance(tmp_path):
    render_dir, vertical, _ = _render_fixture(tmp_path)
    source_dir = tmp_path / "review"
    (source_dir / "masks").mkdir(parents=True)
    _save_mask(source_dir / "masks" / "real.png", vertical)
    source_manifest = source_dir / "sources.csv"
    _write_source_manifest(source_manifest, [
        _source_row(source_group=""),
    ])

    with pytest.raises(ValueError, match="missing provenance.*source_group"):
        build_bank.main(_build_args(
            render_dir,
            tmp_path / "clean.npz",
            "--clean",
            "--representation", "exact_cosine",
            "--source-manifest", str(source_manifest),
        ))


def test_source_manifest_acceptance_is_fail_closed(tmp_path):
    render_dir, vertical, _ = _render_fixture(tmp_path)
    source_dir = tmp_path / "review"
    (source_dir / "masks").mkdir(parents=True)
    _save_mask(source_dir / "masks" / "real.png", vertical)
    source_manifest = source_dir / "sources.csv"
    _write_source_manifest(source_manifest, [
        _source_row(accepted="maybe"),
    ])

    with pytest.raises(ValueError, match="explicit true/false"):
        build_bank.main(_build_args(
            render_dir,
            tmp_path / "clean.npz",
            "--clean",
            "--source-manifest", str(source_manifest),
        ))


def test_bank_builder_refuses_explicit_ablation_only_source(tmp_path):
    _render_dir, vertical, _ = _render_fixture(tmp_path)
    source_dir = tmp_path / "review"
    (source_dir / "masks").mkdir(parents=True)
    _save_mask(source_dir / "masks" / "real.png", vertical)
    source_manifest = source_dir / "sources.csv"
    row = _source_row()
    _bind_ablation_row(source_dir, row)
    with source_manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SOURCE_COLUMNS)
        writer.writeheader()
        writer.writerow(row)

    with pytest.raises(ValueError, match="explicitly forbids bank inclusion"):
        build_bank.load_source_manifest(source_manifest)

    features, records, counts = build_bank.load_source_manifest(
        source_manifest, allow_ablation_only=True
    )
    assert len(features) == len(records) == counts["included"] == 1


@pytest.mark.parametrize("authorization", ["", "yes", "1", "TRUE"])
def test_deployable_source_requires_canonical_explicit_authorization(
    tmp_path, authorization,
):
    _render_dir, vertical, _ = _render_fixture(tmp_path)
    source_dir = tmp_path / "review"
    (source_dir / "masks").mkdir(parents=True)
    _save_mask(source_dir / "masks" / "real.png", vertical)
    source_manifest = source_dir / "sources.csv"
    _write_source_manifest(source_manifest, [
        _source_row(bank_inclusion_authorized=authorization),
    ])

    with pytest.raises(ValueError, match="requires explicit"):
        build_bank.load_source_manifest(source_manifest)


def test_ablation_source_requires_cryptographic_evidence_binding(tmp_path):
    _render_dir, vertical, _ = _render_fixture(tmp_path)
    source_dir = tmp_path / "review"
    (source_dir / "masks").mkdir(parents=True)
    _save_mask(source_dir / "masks" / "real.png", vertical)
    source_manifest = source_dir / "sources.csv"
    row = _source_row(
        intended_use="offline_descriptor_ablation_only",
        bank_inclusion_authorized="false",
    )
    _write_source_manifest(source_manifest, [row])

    with pytest.raises(ValueError, match="missing evidence binding"):
        build_bank.load_source_manifest(
            source_manifest, allow_ablation_only=True
        )


def test_ablation_source_detects_changed_mask_bytes(tmp_path):
    _render_dir, vertical, horizontal = _render_fixture(tmp_path)
    source_dir = tmp_path / "review"
    (source_dir / "masks").mkdir(parents=True)
    mask_path = source_dir / "masks" / "real.png"
    _save_mask(mask_path, vertical)
    source_manifest = source_dir / "sources.csv"
    row = _source_row()
    _bind_ablation_row(source_dir, row)
    _write_source_manifest(source_manifest, [row])
    _save_mask(mask_path, horizontal)

    with pytest.raises(ValueError, match="evidence_mask_sha256 mismatch"):
        build_bank.load_source_manifest(
            source_manifest, allow_ablation_only=True
        )


def test_ablation_source_detects_changed_evidence_manifest(tmp_path):
    _render_dir, vertical, _ = _render_fixture(tmp_path)
    source_dir = tmp_path / "review"
    (source_dir / "masks").mkdir(parents=True)
    _save_mask(source_dir / "masks" / "real.png", vertical)
    source_manifest = source_dir / "sources.csv"
    row = _source_row()
    _bind_ablation_row(source_dir, row)
    _write_source_manifest(source_manifest, [row])
    with (source_dir / "manifest.csv").open("a", encoding="utf-8") as handle:
        handle.write("\n")

    with pytest.raises(ValueError, match="evidence_manifest_sha256 mismatch"):
        build_bank.load_source_manifest(
            source_manifest, allow_ablation_only=True
        )


def test_ablation_source_rejects_nonaccepted_review_status(tmp_path):
    _render_dir, vertical, _ = _render_fixture(tmp_path)
    source_dir = tmp_path / "review"
    (source_dir / "masks").mkdir(parents=True)
    _save_mask(source_dir / "masks" / "real.png", vertical)
    source_manifest = source_dir / "sources.csv"
    row = _source_row()
    _bind_ablation_row(
        source_dir, row, review_status="diagnostic_only_occluded"
    )
    _write_source_manifest(source_manifest, [row])

    with pytest.raises(ValueError, match="not an accepted ablation review state"):
        build_bank.load_source_manifest(
            source_manifest, allow_ablation_only=True
        )


def test_ablation_source_rejects_run_that_authorizes_bank_use(tmp_path):
    _render_dir, vertical, _ = _render_fixture(tmp_path)
    source_dir = tmp_path / "review"
    (source_dir / "masks").mkdir(parents=True)
    _save_mask(source_dir / "masks" / "real.png", vertical)
    source_manifest = source_dir / "sources.csv"
    row = _source_row()
    _bind_ablation_row(source_dir, row, run_bank_authorized=True)
    _write_source_manifest(source_manifest, [row])

    with pytest.raises(ValueError, match="run must explicitly forbid"):
        build_bank.load_source_manifest(
            source_manifest, allow_ablation_only=True
        )


def test_source_and_evidence_manifests_reject_duplicate_headers(tmp_path):
    _render_dir, vertical, _ = _render_fixture(tmp_path)
    source_dir = tmp_path / "review"
    (source_dir / "masks").mkdir(parents=True)
    _save_mask(source_dir / "masks" / "real.png", vertical)
    source_manifest = source_dir / "sources.csv"
    row = _source_row()
    _bind_ablation_row(source_dir, row)

    duplicate_source_fields = [*SOURCE_COLUMNS, "bank_inclusion_authorized"]
    with source_manifest.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(duplicate_source_fields)
        writer.writerow([*(row[field] for field in SOURCE_COLUMNS), "false"])
    with pytest.raises(ValueError, match="duplicate columns"):
        build_bank.load_source_manifest(
            source_manifest, allow_ablation_only=True
        )

    _write_source_manifest(source_manifest, [row])
    evidence_manifest = source_dir / "manifest.csv"
    rows = list(csv.reader(evidence_manifest.open(newline="")))
    rows[0].append("review_status")
    rows[1].append(rows[1][rows[0].index("review_status")])
    with evidence_manifest.open("w", newline="") as handle:
        csv.writer(handle).writerows(rows)
    row["evidence_manifest_sha256"] = hashlib.sha256(
        evidence_manifest.read_bytes()
    ).hexdigest()
    run_path = source_dir / "run.json"
    run = json.loads(run_path.read_text())
    run["manifest_sha256"] = row["evidence_manifest_sha256"]
    run_path.write_text(json.dumps(run))
    row["evidence_run_sha256"] = hashlib.sha256(run_path.read_bytes()).hexdigest()
    _write_source_manifest(source_manifest, [row])
    with pytest.raises(ValueError, match="evidence manifest has duplicate columns"):
        build_bank.load_source_manifest(
            source_manifest, allow_ablation_only=True
        )


def test_ablation_evidence_run_rejects_duplicate_json_keys(tmp_path):
    _render_dir, vertical, _ = _render_fixture(tmp_path)
    source_dir = tmp_path / "review"
    (source_dir / "masks").mkdir(parents=True)
    _save_mask(source_dir / "masks" / "real.png", vertical)
    source_manifest = source_dir / "sources.csv"
    row = _source_row()
    _bind_ablation_row(source_dir, row)
    run_path = source_dir / "run.json"
    ambiguous = run_path.read_text().replace(
        '"bank_inclusion_authorized": false',
        '"bank_inclusion_authorized": false, "bank_inclusion_authorized": false',
        1,
    )
    run_path.write_text(ambiguous)
    row["evidence_run_sha256"] = hashlib.sha256(run_path.read_bytes()).hexdigest()
    _write_source_manifest(source_manifest, [row])

    with pytest.raises(ValueError, match="repeats key"):
        build_bank.load_source_manifest(
            source_manifest, allow_ablation_only=True
        )


def test_bank_outputs_cannot_replace_input_provenance(tmp_path):
    render_dir, vertical, _ = _render_fixture(tmp_path)
    source_dir = tmp_path / "review"
    (source_dir / "masks").mkdir(parents=True)
    _save_mask(source_dir / "masks" / "real.png", vertical)
    source_manifest = source_dir / "sources.csv"
    _write_source_manifest(source_manifest, [_source_row()])
    asset_registry = source_dir / "assets.csv"
    asset_registry.write_text("protected input\n", encoding="utf-8")

    with pytest.raises(ValueError, match="protected immutable artifact"):
        build_bank.main(_build_args(
            render_dir,
            tmp_path / "candidate.npz",
            "--clean",
            "--representation", "exact_cosine",
            "--source-manifest", str(source_manifest),
            "--manifest-out", str(source_manifest),
        ))
    with pytest.raises(ValueError, match="protected immutable artifact"):
        build_bank.main(_build_args(
            render_dir,
            render_dir / "candidate.npz",
            "--clean",
            "--representation", "exact_cosine",
            "--source-manifest", str(source_manifest),
        ))
    with pytest.raises(ValueError, match="protected immutable artifact"):
        build_bank.main(_build_args(
            render_dir,
            tmp_path / "candidate.npz",
            "--clean",
            "--representation", "exact_cosine",
            "--source-manifest", str(source_manifest),
            "--asset-registry", str(asset_registry),
            "--manifest-out", str(asset_registry),
        ))


def test_clean_mode_rejects_unmanifested_legacy_reals(tmp_path):
    render_dir, _, _ = _render_fixture(tmp_path)
    with pytest.raises(ValueError, match="forbids legacy --reals"):
        build_bank.main(_build_args(
            render_dir,
            tmp_path / "clean.npz",
            "--clean", "--reals", str(tmp_path / "legacy"),
        ))


@pytest.mark.parametrize("mesh_args", [[], ["--mesh-id", "legacy_mesh"]])
def test_clean_mode_requires_explicit_non_sentinel_mesh_id(tmp_path, mesh_args):
    render_dir, _, _ = _render_fixture(tmp_path)
    with pytest.raises(ValueError, match="explicit stable --mesh-id"):
        build_bank.main([
            "--renders-dir", str(render_dir),
            "--out", str(tmp_path / "clean.npz"),
            "--clean",
            *mesh_args,
        ])


def test_combined_bank_rejects_cross_family_memory_id_collision(tmp_path):
    render_dir, _, horizontal = _render_fixture(tmp_path)
    source_dir = tmp_path / "review"
    (source_dir / "masks").mkdir(parents=True)
    _save_mask(source_dir / "masks" / "real.png", horizontal)
    source_manifest = source_dir / "sources.csv"
    _write_source_manifest(source_manifest, [
        _source_row(memory_id="render:mesh-a:front"),
    ])

    with pytest.raises(ValueError, match="duplicate memory_id.*combined bank"):
        build_bank.main(_build_args(
            render_dir,
            tmp_path / "clean.npz",
            "--clean",
            "--representation", "exact_cosine",
            "--source-manifest", str(source_manifest),
        ))


def test_legacy_rff_mode_remains_available(tmp_path):
    render_dir, _, _ = _render_fixture(tmp_path)
    out = tmp_path / "legacy.npz"
    assert build_bank.main(_build_args(
        render_dir,
        out,
        "--no-aug", "--representation", "rff", "--rff-dim", "32",
    )) == 0

    bank = Bank.load(out)
    assert bank.representation == "rff"
    assert bank.encoder is not None
    assert bank.M.shape == (2, 32)
    assert out.with_suffix(".manifest.csv").is_file()


def test_prune_threshold_drops_similar_prunable_rows_as_aliases():
    c = 0.98
    feature = np.array([
        [1.0, 0.0],
        [c, float(np.sqrt(1 - c * c))],
        [0.0, 1.0],
    ], dtype=np.float32)
    records = [
        {"memory_id": "render:a", "family": "render"},
        {"memory_id": "render:b", "family": "render"},
        {"memory_id": "render:c", "family": "render"},
    ]
    kept, aliases = build_bank.dedupe_with_aliases(
        feature, records, prune_thresh=0.97, prunable=[True, True, True])
    assert kept == [0, 2]
    assert [[row["memory_id"] for row in group] for group in aliases] == [
        ["render:b"], [],
    ]


def test_prune_threshold_never_drops_non_prunable_rows():
    c = 0.98
    feature = np.array([
        [1.0, 0.0],
        [c, float(np.sqrt(1 - c * c))],
    ], dtype=np.float32)
    records = [
        {"memory_id": "render:a", "family": "render"},
        {"memory_id": "real:x", "family": "real"},
    ]
    kept, aliases = build_bank.dedupe_with_aliases(
        feature, records, prune_thresh=0.97, prunable=[True, False])
    assert kept == [0, 1]
    assert aliases == [[], []]


def test_prune_threshold_validates_inputs():
    feature = np.eye(2, dtype=np.float32)
    records = [{"memory_id": "a"}, {"memory_id": "b"}]
    with pytest.raises(ValueError):
        build_bank.dedupe_with_aliases(
            feature, records, prune_thresh=0.97, prunable=[True])
    with pytest.raises(ValueError):
        build_bank.dedupe_with_aliases(
            feature, records, prune_thresh=1.5, prunable=[True, True])
    with pytest.raises(ValueError):
        build_bank.dedupe_with_aliases(
            feature, records, prune_thresh=0.97, prunable=None)


def test_render_dedupe_threshold_prunes_near_duplicate_renders(tmp_path):
    render_dir, vertical, _ = _render_fixture(tmp_path)
    near_dup = vertical.copy()
    near_dup[8:10, 30:32] = True
    _save_mask(render_dir / "front2.png", near_dup)
    with (render_dir / "manifest.csv").open("a", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filename", "yaw_deg", "pitch_deg", "roll_deg"])
        writer.writerow({
            "filename": "front2.png", "yaw_deg": 5,
            "pitch_deg": -85, "roll_deg": 0,
        })

    out = tmp_path / "pruned.npz"
    assert build_bank.main(_build_args(
        render_dir, out,
        "--no-aug", "--representation", "rff", "--rff-dim", "32",
        "--render-dedupe-threshold", "0.97",
    )) == 0
    bank = Bank.load(out)
    assert bank.M.shape[0] == 2

    # Without the flag the near-duplicate render survives (cos < 0.9999).
    baseline_out = tmp_path / "unpruned.npz"
    assert build_bank.main(_build_args(
        render_dir, baseline_out,
        "--no-aug", "--representation", "rff", "--rff-dim", "32",
    )) == 0
    assert Bank.load(baseline_out).M.shape[0] == 3


def test_output_sidecar_keeps_each_dedupe_alias(tmp_path):
    feature = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                       dtype=np.float32)
    records = [
        {"memory_id": "a", "source_group": "g1"},
        {"memory_id": "b", "source_group": "g2"},
        {"memory_id": "c", "source_group": "g3"},
    ]
    kept, aliases = build_bank.dedupe_with_aliases(feature, records)
    assert kept == [0, 2]
    assert [[row["memory_id"] for row in group] for group in aliases] == [
        ["b"], [],
    ]


def test_no_renders_builds_reals_only_bank(tmp_path):
    harvest = tmp_path / "harvest" / "sil"
    harvest.mkdir(parents=True)
    ship = np.zeros((40, 80), dtype=bool)
    ship[22:34, 6:74] = True
    ship[10:22, 48:60] = True
    other = np.zeros((40, 80), dtype=bool)
    other[16:30, 10:70] = True
    Image.fromarray(ship.astype(np.uint8) * 255, "L").save(
        harvest / "boat__f0000.png")
    Image.fromarray(other.astype(np.uint8) * 255, "L").save(
        harvest / "boat__f0001.png")
    out = tmp_path / "boat.npz"
    assert build_bank.main([
        "--no-renders", "--no-aug", "--rff-dim", "32",
        "--reals", str(tmp_path / "harvest"),
        "--out", str(out),
    ]) == 0
    bank = Bank.load(out)
    assert bank.M.shape[0] == 2
    assert [tuple(p) for p in bank.poses] == [(0.0, 0.0, 0.0)] * 2


def test_no_renders_rejects_clean_mode(tmp_path):
    with pytest.raises(ValueError, match="clean requires render"):
        build_bank.main([
            "--clean", "--no-renders", "--mesh-id", "mesh-a",
            "--source-manifest", str(tmp_path / "sources.csv"),
            "--out", str(tmp_path / "clean.npz"),
        ])
