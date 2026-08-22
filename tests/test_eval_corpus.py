import csv
import json
import shutil

import numpy as np
import pytest
from PIL import Image

from eval_corpus import main as cli_main
from hdc_det.eval_corpus import (
    CorpusError,
    freeze_corpora,
    ingest_manual_mask,
    sha256_file,
    validate_source_registry,
    verify_frozen_corpus,
)


def _write_image(path, *, width=20, height=16, value=80):
    pixels = np.full((height, width, 3), value, dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    return path


def _write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _source_row(asset, *, source_id="src1", clip_id="clip1", group="group1"):
    return {
        "source_id": source_id,
        "clip_id": clip_id,
        "source_group": group,
        "asset_path": asset.name,
        "asset_sha256": sha256_file(asset),
        "domain": "real",
        "media_type": "image",
        "origin": "fixture",
        "license": "test-only",
        "collection_group": "fixture-collection",
    }


def _write_registry(tmp_path, rows):
    fields = (
        "source_id",
        "clip_id",
        "source_group",
        "asset_path",
        "asset_sha256",
        "domain",
        "media_type",
        "origin",
        "license",
        "collection_group",
    )
    return _write_csv(tmp_path / "sources.csv", fields, rows)


def _mask(path, index=0, *, width=20, height=16):
    array = np.zeros((height, width), dtype=np.uint8)
    x = 1 + index
    array[3:10, x : x + 5] = 255
    Image.fromarray(array).save(path)
    return path


def _policy(path, rows):
    fields = (
        "clip_id",
        "include",
        "label",
        "split",
        "negative_kind",
        "object_class",
        "junk_type",
        "review_status",
        "reviewer_id",
        "reviewed_at",
        "reason",
        "suspect",
    )
    return _write_csv(path, fields, rows)


def _accepted_policy(clip_id="clip1", **overrides):
    row = {
        "clip_id": clip_id,
        "include": "true",
        "label": "confuser",
        "split": "test",
        "negative_kind": "object_confuser",
        "object_class": "bird",
        "junk_type": "",
        "review_status": "accepted",
        "reviewer_id": "reviewer-1",
        "reviewed_at": "2026-07-15T12:00:00Z",
        "reason": "verified non-target",
        "suspect": "false",
    }
    row.update(overrides)
    return row


def _build_two_row_freeze(tmp_path):
    asset = _write_image(tmp_path / "source.png")
    registry = _write_registry(tmp_path, [_source_row(asset)])
    candidate = tmp_path / "candidate"
    for index in range(2):
        ingest_manual_mask(
            registry,
            candidate,
            source_id="src1",
            mask_path=_mask(tmp_path / f"manual-{index}.png", index=index),
            negative_kind="object_confuser",
            object_class="bird",
            row=index,
        )
    policy = _policy(tmp_path / "policy.csv", [_accepted_policy()])
    frozen = tmp_path / "frozen"
    freeze_corpora(
        registry,
        [candidate],
        policy,
        frozen,
        freeze_id="fixture_v1",
        max_per_source_group=2,
    )
    return registry, candidate, policy, frozen


def test_source_registry_validates_hashes_and_allows_shared_source_group(tmp_path):
    first = _write_image(tmp_path / "first.png", value=10)
    second = _write_image(tmp_path / "second.png", value=20)
    registry = _write_registry(
        tmp_path,
        [
            _source_row(first, source_id="s1", clip_id="c1", group="shared"),
            _source_row(second, source_id="s2", clip_id="c2", group="shared"),
        ],
    )

    sources = validate_source_registry(registry)

    assert len(sources) == 2
    assert {row["source_group"] for row in sources} == {"shared"}
    assert all(row["asset_path"].startswith(str(tmp_path)) for row in sources)


@pytest.mark.parametrize("duplicate_field", ["source_id", "clip_id"])
def test_source_registry_rejects_duplicate_identity_fields(tmp_path, duplicate_field):
    first = _write_image(tmp_path / "first.png", value=10)
    second = _write_image(tmp_path / "second.png", value=20)
    one = _source_row(first, source_id="s1", clip_id="c1", group="g1")
    two = _source_row(second, source_id="s2", clip_id="c2", group="g2")
    two[duplicate_field] = one[duplicate_field]
    registry = _write_registry(tmp_path, [one, two])

    with pytest.raises(CorpusError, match=f"duplicate {duplicate_field}"):
        validate_source_registry(registry)


def test_source_registry_rejects_asset_hash_mismatch(tmp_path):
    asset = _write_image(tmp_path / "source.png")
    row = _source_row(asset)
    row["asset_sha256"] = "0" * 64
    registry = _write_registry(tmp_path, [row])

    with pytest.raises(CorpusError, match="asset_sha256 mismatch"):
        validate_source_registry(registry)


def test_ingest_manual_mask_writes_compatible_provenance_atomically(tmp_path):
    asset = _write_image(tmp_path / "source.png")
    registry = _write_registry(tmp_path, [_source_row(asset)])
    manual = _mask(tmp_path / "manual.png")
    candidate = tmp_path / "candidate"

    record = ingest_manual_mask(
        registry,
        candidate,
        source_id="src1",
        mask_path=manual,
        negative_kind="object_confuser",
        object_class="bird",
        review_status="accepted",
        reviewer_id="reviewer-1",
        reviewed_at="2026-07-15T12:00:00Z",
    )

    assert record["label"] == "confuser"
    assert record["group"] == record["source_group"] == "group1"
    assert record["area"] == 35
    assert record["bbox_w"] == 5
    assert (candidate / record["mask_path"]).is_file()
    assert record["mask_sha256"] == sha256_file(candidate / record["mask_path"])
    with open(candidate / "manifest.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["sample_id"] == record["sample_id"]
    assert rows[0]["review_status"] == "accepted"

    with pytest.raises(CorpusError, match="duplicate sample_id"):
        ingest_manual_mask(
            registry,
            candidate,
            source_id="src1",
            mask_path=manual,
            negative_kind="object_confuser",
            object_class="bird",
            review_status="accepted",
            reviewer_id="reviewer-1",
            reviewed_at="2026-07-15T12:00:00Z",
        )


def test_ingest_rejects_nonbinary_empty_wrong_size_and_bad_subtype(tmp_path):
    asset = _write_image(tmp_path / "source.png")
    registry = _write_registry(tmp_path, [_source_row(asset)])
    candidate = tmp_path / "candidate"

    grayscale = np.zeros((16, 20), dtype=np.uint8)
    grayscale[2:5, 2:5] = 128
    Image.fromarray(grayscale).save(tmp_path / "gray.png")
    with pytest.raises(CorpusError, match="must be binary"):
        ingest_manual_mask(
            registry,
            candidate,
            source_id="src1",
            mask_path=tmp_path / "gray.png",
            negative_kind="object_confuser",
            object_class="bird",
        )

    Image.fromarray(np.zeros((16, 20), dtype=np.uint8)).save(tmp_path / "empty.png")
    with pytest.raises(CorpusError, match="nonempty"):
        ingest_manual_mask(
            registry,
            candidate,
            source_id="src1",
            mask_path=tmp_path / "empty.png",
            negative_kind="object_confuser",
            object_class="bird",
        )

    wrong = _mask(tmp_path / "wrong.png", width=19)
    with pytest.raises(CorpusError, match="full-frame"):
        ingest_manual_mask(
            registry,
            candidate,
            source_id="src1",
            mask_path=wrong,
            negative_kind="object_confuser",
            object_class="bird",
        )

    valid = _mask(tmp_path / "valid.png")
    with pytest.raises(CorpusError, match="requires object_class"):
        ingest_manual_mask(
            registry,
            candidate,
            source_id="src1",
            mask_path=valid,
            negative_kind="object_confuser",
        )
    assert not (candidate / "manifest.csv").exists()


def test_video_ingest_rejects_frame_outside_actual_frame_count(tmp_path):
    cv2 = pytest.importorskip("cv2")
    video = tmp_path / "source.avi"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (20, 16)
    )
    if not writer.isOpened():
        pytest.skip("MJPG VideoWriter is unavailable")
    try:
        for value in (20, 40, 60):
            writer.write(np.full((16, 20, 3), value, dtype=np.uint8))
    finally:
        writer.release()
    row = _source_row(video)
    row["media_type"] = "video"
    registry = _write_registry(tmp_path, [row])
    manual = _mask(tmp_path / "manual.png")

    with pytest.raises(CorpusError, match="outside source video range 0..2"):
        ingest_manual_mask(
            registry,
            tmp_path / "candidate",
            source_id="src1",
            mask_path=manual,
            negative_kind="object_confuser",
            object_class="bird",
            frame=3,
        )

    record = ingest_manual_mask(
        registry,
        tmp_path / "candidate",
        source_id="src1",
        mask_path=manual,
        negative_kind="object_confuser",
        object_class="bird",
        frame=2,
    )
    assert record["frame"] == 2


def test_freeze_dedupes_caps_binds_and_verifies_end_to_end(tmp_path):
    asset = _write_image(tmp_path / "source.png")
    registry = _write_registry(tmp_path, [_source_row(asset)])
    candidate = tmp_path / "candidate"
    records = []
    for index in range(4):
        manual = _mask(tmp_path / f"manual-{index}.png", index=index)
        records.append(
            ingest_manual_mask(
                registry,
                candidate,
                source_id="src1",
                mask_path=manual,
                negative_kind="object_confuser",
                object_class="bird",
                row=index,
            )
        )

    # A second base corpus repeats one exact mask under the same leakage group.
    base = tmp_path / "base"
    (base / "masks").mkdir(parents=True)
    shutil.copyfile(
        candidate / records[0]["mask_path"], base / "masks" / "duplicate.png"
    )
    _write_csv(
        base / "manifest.csv",
        ("mask_path", "clip_id", "row", "frame", "suspect"),
        [
            {
                "mask_path": "masks/duplicate.png",
                "clip_id": "clip1",
                "row": 99,
                "frame": 99,
                "suspect": 0,
            }
        ],
    )
    policy = _policy(tmp_path / "policy.csv", [_accepted_policy()])
    frozen = tmp_path / "frozen"

    freeze = freeze_corpora(
        registry,
        [candidate, base],
        policy,
        frozen,
        freeze_id="negative_v1",
        max_per_source_group=2,
    )
    verified = verify_frozen_corpus(frozen)

    assert verified["verified"] is True
    assert freeze["counts"]["rows"] == 2
    assert freeze["counts"]["source_groups"] == 1
    selection = json.loads((frozen / "selection_policy.json").read_text())
    assert selection["selection_counts"] == {
        "input_rows": 5,
        "policy_excluded_rows": 0,
        "included_before_dedupe": 5,
        "exact_duplicates_removed": 1,
        "rows_after_dedupe": 4,
        "rows_removed_by_cap": 2,
        "frozen_rows": 2,
    }
    with open(frozen / "manifest.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["label"] for row in rows} == {"confuser"}
    assert {row["negative_kind"] for row in rows} == {"object_confuser"}
    assert {row["review_status"] for row in rows} == {"accepted"}
    assert all((frozen / row["mask_path"]).is_file() for row in rows)

    with pytest.raises(CorpusError, match="refusing to overwrite"):
        freeze_corpora(
            registry,
            [candidate],
            policy,
            frozen,
            freeze_id="negative_v1",
            max_per_source_group=2,
        )

    first_mask = frozen / rows[0]["mask_path"]
    first_mask.write_bytes(b"tampered")
    with pytest.raises(CorpusError, match="mask hash mismatch"):
        verify_frozen_corpus(frozen)


def test_freeze_requires_complete_accepted_policy(tmp_path):
    first = _write_image(tmp_path / "first.png", value=10)
    second = _write_image(tmp_path / "second.png", value=20)
    registry = _write_registry(
        tmp_path,
        [
            _source_row(first, source_id="s1", clip_id="c1", group="g1"),
            _source_row(second, source_id="s2", clip_id="c2", group="g2"),
        ],
    )
    candidate = tmp_path / "candidate"
    for source_id, index in (("s1", 0), ("s2", 1)):
        ingest_manual_mask(
            registry,
            candidate,
            source_id=source_id,
            mask_path=_mask(tmp_path / f"{source_id}.png", index=index),
            negative_kind="object_confuser",
            object_class="bird",
        )
    incomplete = _policy(tmp_path / "incomplete.csv", [_accepted_policy("c1")])
    with pytest.raises(CorpusError, match="cover input clips exactly"):
        freeze_corpora(
            registry,
            [candidate],
            incomplete,
            tmp_path / "frozen-a",
            freeze_id="v1",
            max_per_source_group=2,
        )

    rejected = _policy(
        tmp_path / "rejected.csv",
        [
            _accepted_policy("c1"),
            _accepted_policy("c2", review_status="pending"),
        ],
    )
    with pytest.raises(CorpusError, match="must have accepted review"):
        freeze_corpora(
            registry,
            [candidate],
            rejected,
            tmp_path / "frozen-b",
            freeze_id="v1",
            max_per_source_group=2,
        )


def test_freeze_rejects_duplicate_sample_id_across_input_corpora(tmp_path):
    asset = _write_image(tmp_path / "source.png")
    registry = _write_registry(tmp_path, [_source_row(asset)])
    candidate = tmp_path / "candidate"
    ingest_manual_mask(
        registry,
        candidate,
        source_id="src1",
        mask_path=_mask(tmp_path / "manual.png"),
        negative_kind="object_confuser",
        object_class="bird",
    )
    clone = tmp_path / "candidate-clone"
    shutil.copytree(candidate, clone)
    policy = _policy(tmp_path / "policy.csv", [_accepted_policy()])

    with pytest.raises(CorpusError, match="duplicate sample_id.*across input corpora"):
        freeze_corpora(
            registry,
            [candidate, clone],
            policy,
            tmp_path / "frozen",
            freeze_id="v1",
            max_per_source_group=2,
        )


@pytest.mark.parametrize(
    "field",
    ["source_asset_sha256", "source_registry_sha256"],
)
def test_freeze_rejects_candidate_source_binding_mismatch(tmp_path, field):
    asset = _write_image(tmp_path / "source.png")
    registry = _write_registry(tmp_path, [_source_row(asset)])
    candidate = tmp_path / "candidate"
    ingest_manual_mask(
        registry,
        candidate,
        source_id="src1",
        mask_path=_mask(tmp_path / "manual.png"),
        negative_kind="object_confuser",
        object_class="bird",
    )
    with open(candidate / "manifest.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    rows[0][field] = "0" * 64
    _write_csv(candidate / "manifest.csv", fields, rows)
    policy = _policy(tmp_path / "policy.csv", [_accepted_policy()])

    with pytest.raises(CorpusError, match=f"{field} mismatch"):
        freeze_corpora(
            registry,
            [candidate],
            policy,
            tmp_path / "frozen",
            freeze_id="v1",
            max_per_source_group=2,
        )


@pytest.mark.parametrize("field", ["source_asset_sha256", "source_registry_sha256"])
def test_modern_candidate_cannot_blank_source_binding(tmp_path, field):
    asset = _write_image(tmp_path / "source.png")
    registry = _write_registry(tmp_path, [_source_row(asset)])
    candidate = tmp_path / "candidate"
    ingest_manual_mask(
        registry,
        candidate,
        source_id="src1",
        mask_path=_mask(tmp_path / "manual.png"),
        negative_kind="object_confuser",
        object_class="bird",
    )
    with open(candidate / "manifest.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    rows[0][field] = ""
    _write_csv(candidate / "manifest.csv", fields, rows)
    policy = _policy(tmp_path / "policy.csv", [_accepted_policy()])

    with pytest.raises(CorpusError, match=f"invalid/blank {field}"):
        freeze_corpora(
            registry,
            [candidate],
            policy,
            tmp_path / "frozen",
            freeze_id="v1",
            max_per_source_group=2,
        )


def test_freeze_rejects_shared_source_group_across_splits(tmp_path):
    first = _write_image(tmp_path / "first.png", value=10)
    second = _write_image(tmp_path / "second.png", value=20)
    registry = _write_registry(
        tmp_path,
        [
            _source_row(first, source_id="s1", clip_id="c1", group="shared"),
            _source_row(second, source_id="s2", clip_id="c2", group="shared"),
        ],
    )
    candidate = tmp_path / "candidate"
    for source_id, index in (("s1", 0), ("s2", 1)):
        ingest_manual_mask(
            registry,
            candidate,
            source_id=source_id,
            mask_path=_mask(tmp_path / f"{source_id}.png", index=index),
            negative_kind="object_confuser",
            object_class="bird",
        )
    policy = _policy(
        tmp_path / "policy.csv",
        [
            _accepted_policy("c1", split="dev"),
            _accepted_policy("c2", split="test"),
        ],
    )

    with pytest.raises(CorpusError, match="source_group cannot span splits"):
        freeze_corpora(
            registry,
            [candidate],
            policy,
            tmp_path / "frozen",
            freeze_id="v1",
            max_per_source_group=2,
        )


def test_verify_rejects_duplicate_sample_id_even_with_updated_file_binding(tmp_path):
    _registry, _candidate, _policy_path, frozen = _build_two_row_freeze(tmp_path)
    manifest = frozen / "manifest.csv"
    with open(manifest, newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    rows[1]["sample_id"] = rows[0]["sample_id"]
    _write_csv(manifest, fields, rows)
    freeze_path = frozen / "freeze.json"
    freeze = json.loads(freeze_path.read_text())
    freeze["files"]["manifest.csv"] = sha256_file(manifest)
    freeze_path.write_text(json.dumps(freeze), encoding="utf-8")

    with pytest.raises(CorpusError, match="duplicate frozen sample_id"):
        verify_frozen_corpus(frozen)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ("algorithm", "selection policy algorithm mismatch"),
        ("count", "selection counts violate cap invariant"),
        ("cap", "exceeds selection cap"),
    ],
)
def test_verify_semantically_validates_selection_policy(tmp_path, mutation, match):
    _registry, _candidate, _policy_path, frozen = _build_two_row_freeze(tmp_path)
    selection_path = frozen / "selection_policy.json"
    selection = json.loads(selection_path.read_text())
    if mutation == "algorithm":
        selection["algorithm"] = "bank-score-selection"
    elif mutation == "count":
        selection["selection_counts"]["frozen_rows"] += 1
    elif mutation == "cap":
        selection["max_per_source_group"] = 1
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    freeze_path = frozen / "freeze.json"
    freeze = json.loads(freeze_path.read_text())
    freeze["files"]["selection_policy.json"] = sha256_file(selection_path)
    freeze_path.write_text(json.dumps(freeze), encoding="utf-8")

    with pytest.raises(CorpusError, match=match):
        verify_frozen_corpus(frozen)


def test_verify_binds_each_row_to_declared_input_manifest_digest(tmp_path):
    _registry, _candidate, _policy_path, frozen = _build_two_row_freeze(tmp_path)
    manifest = frozen / "manifest.csv"
    with open(manifest, newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    rows[0]["input_manifest_sha256"] = "0" * 64
    _write_csv(manifest, fields, rows)
    freeze_path = frozen / "freeze.json"
    freeze = json.loads(freeze_path.read_text())
    freeze["files"]["manifest.csv"] = sha256_file(manifest)
    freeze_path.write_text(json.dumps(freeze), encoding="utf-8")

    with pytest.raises(CorpusError, match="absent from selection_policy"):
        verify_frozen_corpus(frozen)


def test_cli_sources_validate_and_verify(tmp_path, capsys):
    asset = _write_image(tmp_path / "source.png")
    registry = _write_registry(tmp_path, [_source_row(asset)])

    assert cli_main(["sources-validate", "--sources", str(registry)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert payload["source_count"] == 1

    manual = _mask(tmp_path / "manual.png")
    candidate = tmp_path / "candidate"
    assert (
        cli_main(
            [
                "ingest-mask",
                "--sources",
                str(registry),
                "--candidate",
                str(candidate),
                "--source-id",
                "src1",
                "--mask",
                str(manual),
                "--negative-kind",
                "segmentation_junk",
                "--junk-type",
                "background_blob",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["ingested"] is True

    policy = _policy(
        tmp_path / "policy.csv",
        [
            _accepted_policy(
                negative_kind="segmentation_junk",
                object_class="",
                junk_type="background_blob",
            )
        ],
    )
    frozen = tmp_path / "frozen"
    assert (
        cli_main(
            [
                "freeze",
                "--sources",
                str(registry),
                "--corpus",
                str(candidate),
                "--clip-policy",
                str(policy),
                "--out",
                str(frozen),
                "--freeze-id",
                "cli_v1",
                "--max-per-source-group",
                "3",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["frozen"] is True
    assert cli_main(["verify", "--corpus", str(frozen)]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True
