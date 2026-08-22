import csv
import dataclasses
import json

import pytest

from asset_registry import main as cli_main
from hdc_det.asset_registry import (
    ASSET_FIELDS,
    AssetRegistryError,
    load_asset_registry,
    load_positive_mesh_index,
    load_positive_source_index,
    sha256_file,
    validate_asset_record,
    validate_positive_mesh_binding,
    validate_positive_source_binding,
    write_asset_registry,
)


def _asset(tmp_path, name="source.bin", content=b"source bytes"):
    path = tmp_path / name
    path.write_bytes(content)
    return path


def _record(asset, **overrides):
    record = {
        "schema_version": 1,
        "asset_id": "commons_shahed_001",
        "source_url": "https://commons.wikimedia.org/wiki/File:Shahed_example.jpg",
        "source_type": "image",
        "license_id": "CC-BY-SA-4.0",
        "license_status": "verified",
        "attribution": "Example Author / Wikimedia Commons",
        "local_path": asset.name,
        "sha256": sha256_file(asset),
        "airframe_identity": "shahed_136",
        "role": "positive",
        "source_group": "example_event_2026",
        "mesh_lineage": "not_applicable",
        "review_status": "accepted",
        "identity_status": "confirmed",
        "redistributability_tier": "open_redistributable",
        "reviewer_id": "reviewer_1",
        "reviewed_at": "2026-07-15T12:00:00Z",
        "notes": "Intact broadside view.",
    }
    record.update(overrides)
    return record


def _write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ASSET_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_csv_jsonl_round_trip_is_lossless_sorted_and_immutable(tmp_path):
    first = _asset(tmp_path, "first.bin", b"first")
    second = _asset(tmp_path, "second.bin", b"second")
    rows = [
        _record(
            second,
            asset_id="z_negative",
            source_url="https://example.org/assets/z",
            airframe_identity="bird",
            role="negative",
            source_group="bird_event",
        ),
        _record(first, asset_id="a_positive"),
    ]
    csv_path = _write_csv(tmp_path / "assets.csv", rows)

    loaded = load_asset_registry(csv_path)

    assert [record.asset_id for record in loaded] == ["a_positive", "z_negative"]
    assert dataclasses.is_dataclass(loaded[0])
    with pytest.raises(dataclasses.FrozenInstanceError):
        loaded[0].source_url = "https://example.org/changed"

    jsonl_path = tmp_path / "assets.jsonl"
    write_asset_registry(jsonl_path, loaded)
    assert load_asset_registry(jsonl_path) == loaded

    canonical_csv = tmp_path / "canonical.csv"
    write_asset_registry(canonical_csv, load_asset_registry(jsonl_path))
    assert load_asset_registry(canonical_csv) == loaded


def test_hash_mismatch_and_missing_file_fail_closed(tmp_path):
    asset = _asset(tmp_path)
    row = _record(asset, sha256="0" * 64)
    registry = _write_csv(tmp_path / "bad-hash.csv", [row])

    with pytest.raises(AssetRegistryError, match="sha256 mismatch"):
        load_asset_registry(registry)

    row = _record(asset, local_path="missing.bin")
    registry = _write_csv(tmp_path / "missing.csv", [row])
    with pytest.raises(AssetRegistryError, match="does not exist"):
        load_asset_registry(registry)


@pytest.mark.parametrize("field", ASSET_FIELDS)
def test_every_schema_field_is_required(tmp_path, field):
    asset = _asset(tmp_path)
    row = _record(asset)
    del row[field]

    with pytest.raises(AssetRegistryError, match="schema mismatch"):
        validate_asset_record(row, registry_root=tmp_path)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"source_url": "file:///tmp/source"}, "absolute HTTP"),
        ({"source_url": "https://example.org/a#fragment"}, "without a fragment"),
        ({"local_path": "../outside.bin"}, "escapes"),
        ({"sha256": "A" * 64}, "lowercase hexadecimal"),
        ({"license_id": "unknown"}, "SPDX identifier"),
        ({"source_type": "photo"}, "source_type must be one of"),
        ({"role": "train"}, "role must be one of"),
        ({"review_status": "done"}, "review_status must be one of"),
        ({"identity_status": "maybe"}, "identity_status must be one of"),
    ],
)
def test_invalid_field_values_fail_closed(tmp_path, overrides, message):
    asset = _asset(tmp_path)
    row = _record(asset, **overrides)

    with pytest.raises(AssetRegistryError, match=message):
        validate_asset_record(row, registry_root=tmp_path)


def test_identity_role_review_and_mesh_rules_fail_closed(tmp_path):
    asset = _asset(tmp_path)

    with pytest.raises(AssetRegistryError, match="positive assets"):
        validate_asset_record(
            _record(asset, airframe_identity="shahed_238"),
            registry_root=tmp_path,
        )
    with pytest.raises(AssetRegistryError, match="non-target"):
        validate_asset_record(
            _record(asset, role="negative"), registry_root=tmp_path
        )
    with pytest.raises(AssetRegistryError, match="confirmed or not_applicable"):
        validate_asset_record(
            _record(asset, identity_status="probable"), registry_root=tmp_path
        )
    with pytest.raises(AssetRegistryError, match="requires reviewer_id"):
        validate_asset_record(
            _record(asset, reviewer_id=""), registry_root=tmp_path
        )
    with pytest.raises(AssetRegistryError, match="include a UTC offset"):
        validate_asset_record(
            _record(asset, reviewed_at="2026-07-15T12:00:00"),
            registry_root=tmp_path,
        )
    with pytest.raises(AssetRegistryError, match="concrete mesh_lineage"):
        validate_asset_record(
            _record(asset, source_type="mesh"), registry_root=tmp_path
        )


def test_positive_source_binding_enforces_family_group_and_review(tmp_path):
    photo = _asset(tmp_path, "photo.jpg", b"photo")
    drawing = _asset(tmp_path, "drawing.svg", b"drawing")
    rows = [
        _record(photo, asset_id="photo", source_group="event-a"),
        _record(
            drawing,
            asset_id="drawing",
            source_url="https://example.org/drawing",
            source_type="technical_drawing",
            role="reference",
            source_group="drawing-family",
        ),
    ]
    registry = _write_csv(tmp_path / "assets.csv", rows)
    _path, sources = load_positive_source_index(registry)

    assert validate_positive_source_binding(
        sources,
        asset_id="photo",
        family="real",
        source_group="event-a",
        location="row 1",
    ).sha256 == sha256_file(photo)
    assert validate_positive_source_binding(
        sources,
        asset_id="drawing",
        family="drawing",
        source_group="drawing-family",
        location="row 2",
    ).sha256 == sha256_file(drawing)
    with pytest.raises(AssetRegistryError, match="source_group mismatch"):
        validate_positive_source_binding(
            sources,
            asset_id="photo",
            family="real",
            source_group="spoofed",
            location="row 3",
        )
    with pytest.raises(AssetRegistryError, match="real memory"):
        validate_positive_source_binding(
            sources,
            asset_id="drawing",
            family="real",
            source_group="drawing-family",
            location="row 4",
        )


def test_license_status_and_redistribution_rules_fail_closed(tmp_path):
    asset = _asset(tmp_path)

    with pytest.raises(AssetRegistryError, match="LicenseRef-Unknown"):
        validate_asset_record(
            _record(asset, license_status="unknown"), registry_root=tmp_path
        )
    with pytest.raises(AssetRegistryError, match="may not be marked redistributable"):
        validate_asset_record(
            _record(
                asset,
                license_id="LicenseRef-Unknown",
                license_status="unknown",
            ),
            registry_root=tmp_path,
        )
    with pytest.raises(AssetRegistryError, match="verified or publisher-declared"):
        validate_asset_record(
            _record(asset, license_status="unverified"), registry_root=tmp_path
        )

    valid_restricted = validate_asset_record(
        _record(
            asset,
            license_id="LicenseRef-Unknown",
            license_status="unknown",
            redistributability_tier="research_only",
        ),
        registry_root=tmp_path,
    )
    assert valid_restricted.redistributability_tier == "research_only"


def test_duplicate_ids_paths_headers_and_json_keys_are_rejected(tmp_path):
    first = _asset(tmp_path, "first.bin", b"first")
    second = _asset(tmp_path, "second.bin", b"second")
    duplicate_id = _write_csv(
        tmp_path / "duplicate-id.csv",
        [
            _record(first),
            _record(second, local_path=second.name, sha256=sha256_file(second)),
        ],
    )
    with pytest.raises(AssetRegistryError, match="duplicate asset_id"):
        load_asset_registry(duplicate_id)

    rows = [
        _record(first),
        _record(
            first,
            asset_id="second",
            source_url="https://example.org/second",
        ),
    ]
    duplicate_path = _write_csv(tmp_path / "duplicate-path.csv", rows)
    with pytest.raises(AssetRegistryError, match="duplicate local_path"):
        load_asset_registry(duplicate_path)

    repeated_header = tmp_path / "repeated.csv"
    repeated_header.write_text("asset_id,asset_id\na,b\n", encoding="utf-8")
    with pytest.raises(AssetRegistryError, match="repeats fields"):
        load_asset_registry(repeated_header)

    duplicate_key = tmp_path / "duplicate.jsonl"
    duplicate_key.write_text('{"asset_id":"a","asset_id":"b"}\n', encoding="utf-8")
    with pytest.raises(AssetRegistryError, match="repeats JSON keys"):
        load_asset_registry(duplicate_key)


def test_writer_refuses_overwrite_and_revalidates_output_relative_paths(tmp_path):
    asset = _asset(tmp_path)
    record = validate_asset_record(_record(asset), registry_root=tmp_path)
    output = tmp_path / "out.csv"
    write_asset_registry(output, [record])

    with pytest.raises(AssetRegistryError, match="refusing to overwrite"):
        write_asset_registry(output, [record])

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    with pytest.raises(AssetRegistryError, match="does not exist"):
        write_asset_registry(elsewhere / "out.csv", [record])


def test_overwrite_cannot_change_immutable_source_provenance(tmp_path):
    asset = _asset(tmp_path)
    original = validate_asset_record(_record(asset), registry_root=tmp_path)
    output = tmp_path / "out.csv"
    write_asset_registry(output, [original])

    changed = validate_asset_record(
        _record(asset, source_url="https://example.org/a-different-source"),
        registry_root=tmp_path,
    )
    with pytest.raises(AssetRegistryError, match="source_url.*new asset_id"):
        write_asset_registry(output, [changed], overwrite=True)

    reviewed_more_precisely = validate_asset_record(
        _record(asset, notes="Expanded review note."), registry_root=tmp_path
    )
    write_asset_registry(output, [reviewed_more_precisely], overwrite=True)
    assert load_asset_registry(output)[0].notes == "Expanded review note."


def test_cli_validates_and_converts_with_verified_round_trip(tmp_path, capsys):
    asset = _asset(tmp_path)
    registry = _write_csv(tmp_path / "assets.csv", [_record(asset)])

    assert cli_main(["validate", "--registry", str(registry)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["valid"] is True
    assert summary["asset_count"] == 1
    assert summary["roles"] == {"positive": 1}

    output = tmp_path / "assets.jsonl"
    assert (
        cli_main(
            ["convert", "--registry", str(registry), "--out", str(output)]
        )
        == 0
    )
    converted = json.loads(capsys.readouterr().out)
    assert converted["converted"] is True
    assert load_asset_registry(output) == load_asset_registry(registry)


def test_cli_fails_closed_on_bad_hash(tmp_path):
    asset = _asset(tmp_path)
    registry = _write_csv(
        tmp_path / "assets.csv", [_record(asset, sha256="0" * 64)]
    )

    with pytest.raises(SystemExit, match="operation refused.*sha256 mismatch"):
        cli_main(["validate", "--registry", str(registry)])


def test_positive_mesh_binding_requires_reviewed_registry_bytes_and_lineage(tmp_path):
    mesh = _asset(tmp_path, "shahed.obj", b"audited mesh bytes")
    registry = _write_csv(
        tmp_path / "assets.csv",
        [
            _record(
                mesh,
                asset_id="mesh_a",
                source_type="mesh",
                mesh_lineage="lineage_a",
            )
        ],
    )
    _path, assets = load_positive_mesh_index(registry)
    record = validate_positive_mesh_binding(
        assets,
        asset_id="mesh_a",
        mesh_lineage="lineage_a",
        model_sha256=sha256_file(mesh),
        location="render row",
    )
    assert record.local_path == "shahed.obj"

    with pytest.raises(AssetRegistryError, match="mesh_lineage mismatch"):
        validate_positive_mesh_binding(
            assets,
            asset_id="mesh_a",
            mesh_lineage="fake_independent_lineage",
            model_sha256=sha256_file(mesh),
            location="render row",
        )
    with pytest.raises(AssetRegistryError, match="model SHA-256 mismatch"):
        validate_positive_mesh_binding(
            assets,
            asset_id="mesh_a",
            mesh_lineage="lineage_a",
            model_sha256="0" * 64,
            location="render row",
        )
