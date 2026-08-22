import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

import tools.stage_hard_open_negative_masks as staging_tool
from hdc_det.hard_negative_staging import (
    PROMPT_FIELDS,
    REVIEW_LEDGER_FIELDS,
    load_box_prompts,
    load_verified_review_ledger,
    load_verified_sources,
)
from hdc_det.output_safety import OutputSafetyError


PROVENANCE_FIELDS = (
    "schema_version",
    "asset_id",
    "local_path",
    "sha256",
    "byte_size",
    "width",
    "height",
    "mime_type",
    "object_class",
    "negative_kind",
    "source_group",
    "source_title",
    "landing_url",
    "original_url",
    "license_id",
    "license_url",
    "author",
    "identity_evidence",
    "identity_confidence",
    "view_quality",
    "expected_hardness",
    "expected_hardness_basis",
    "staging_decision",
    "downloaded_utc",
    "notes",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_source_tree(
    tmp_path: Path,
    *,
    source: Path | None = None,
) -> tuple[Path, Path]:
    source = source or tmp_path / "sources"
    originals = source / "originals"
    originals.mkdir(parents=True)
    rows = []
    for index, asset_id in enumerate(("first", "second")):
        path = originals / f"{asset_id}.jpg"
        Image.fromarray(
            np.full((32, 40, 3), 80 + 40 * index, dtype=np.uint8)
        ).save(path)
        rows.append(
            {
                "schema_version": "1",
                "asset_id": asset_id,
                "local_path": f"originals/{path.name}",
                "sha256": _sha(path),
                "byte_size": path.stat().st_size,
                "width": 40,
                "height": 32,
                "mime_type": "image/jpeg",
                "object_class": f"non_shahed_uav.class_{index}",
                "negative_kind": "object_confuser",
                "source_group": f"event_{index}",
                "source_title": f"Source {index}",
                "landing_url": f"https://example.test/page/{index}",
                "original_url": f"https://example.test/original/{index}",
                "license_id": "CC-BY-4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "author": f"Author {index}",
                "identity_evidence": "test fixture",
                "identity_confidence": "confirmed",
                "view_quality": "high_oblique",
                "expected_hardness": "high",
                "expected_hardness_basis": "test fixture",
                "staging_decision": "accepted_for_source_staging",
                "downloaded_utc": "2026-01-01T00:00:00Z",
                "notes": "test fixture",
            }
        )
    provenance = source / "provenance.csv"
    with provenance.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PROVENANCE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return source, provenance


def _write_prompts(path: Path, rows: list[dict[str, object]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PROMPT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_registry_verifies_every_source_and_prompt_preserves_bound_metadata(tmp_path):
    source, provenance = _make_source_tree(tmp_path)
    sources = load_verified_sources(provenance, source_root=source)
    assert [item.asset_id for item in sources] == ["first", "second"]
    assert sources[0].source_group == "event_0"
    assert sources[0].license_id == "CC-BY-4.0"
    assert sources[0].object_class == "non_shahed_uav.class_0"

    prompts = load_box_prompts(
        _write_prompts(
            source / "prompts.csv",
            [
                {
                    "asset_id": "first",
                    "bbox_x1": 2,
                    "bbox_y1": 3,
                    "bbox_x2": 38,
                    "bbox_y2": 30,
                }
            ],
        ),
        sources,
    )
    assert prompts[0].bbox_xyxy == (2.0, 3.0, 38.0, 30.0)

    # Prompting a subset does not stop the loader from validating unprompted
    # registry bytes.
    (source / "originals" / "second.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="source hash mismatch"):
        load_verified_sources(provenance, source_root=source)


def test_prompt_csv_is_exact_one_bounded_box_per_selected_asset(tmp_path):
    source, provenance = _make_source_tree(tmp_path)
    sources = load_verified_sources(provenance, source_root=source)

    extra = source / "extra.csv"
    extra.write_text(
        "asset_id,bbox_x1,bbox_y1,bbox_x2,bbox_y2,notes\n"
        "first,1,1,20,20,not allowed\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="columns must be exactly"):
        load_box_prompts(extra, sources)

    duplicate = _write_prompts(
        source / "duplicate.csv",
        [
            {
                "asset_id": "first",
                "bbox_x1": 1,
                "bbox_y1": 1,
                "bbox_x2": 20,
                "bbox_y2": 20,
            },
            {
                "asset_id": "first",
                "bbox_x1": 2,
                "bbox_y1": 2,
                "bbox_x2": 22,
                "bbox_y2": 22,
            },
        ],
    )
    with pytest.raises(ValueError, match="duplicate prompt"):
        load_box_prompts(duplicate, sources)

    outside = _write_prompts(
        source / "outside.csv",
        [
            {
                "asset_id": "first",
                "bbox_x1": 1,
                "bbox_y1": 1,
                "bbox_x2": 41,
                "bbox_y2": 20,
            }
        ],
    )
    with pytest.raises(ValueError, match="bbox is outside"):
        load_box_prompts(outside, sources)


def _tool_args(tmp_path: Path) -> argparse.Namespace:
    repository = tmp_path / "repo"
    source = (
        repository
        / "data"
        / "open_assets"
        / "staging"
        / "negatives"
        / "hard_open_v2"
    )
    _, provenance = _make_source_tree(tmp_path, source=source)
    prompts = _write_prompts(
        source / "prompts.csv",
        [
            {
                "asset_id": "first",
                "bbox_x1": 5,
                "bbox_y1": 4,
                "bbox_x2": 35,
                "bbox_y2": 29,
            }
        ],
    )
    return argparse.Namespace(
        repository_root=repository,
        source_root=source,
        provenance=provenance,
        prompts=prompts,
        out=source / "derived_sam2_v1",
        model="cached-test-model",
        device="cpu",
        overwrite=False,
    )


def test_review_tool_stages_pending_masks_without_loading_real_sam(tmp_path, monkeypatch):
    args = _tool_args(tmp_path)
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"pinned checkpoint fixture")
    monkeypatch.setattr(
        staging_tool,
        "_resolve_cached_checkpoint",
        lambda _model: ("test-revision", checkpoint),
    )
    monkeypatch.setattr(staging_tool, "_load_predictor", lambda *_args: object())

    def segment(_predictor, image, _bbox):
        masks = np.zeros((3, *image.shape[:2]), dtype=bool)
        masks[0, 8:24, 10:30] = True
        masks[1, 5:28, 7:34] = True
        masks[2, 3:30, 5:36] = True
        return masks, np.asarray([0.2, 0.9, 0.3]), 1

    monkeypatch.setattr(staging_tool, "_segment_box", segment)
    rows = staging_tool.stage(args)
    assert len(rows) == 1

    run = json.loads((args.out / "run.json").read_text(encoding="utf-8"))
    assert run["bank_read"] is False
    assert run["bank_inclusion_authorized"] is False
    assert run["evaluation_inclusion_authorized"] is False
    assert run["offline_model_loading"] is True
    assert run["verified_registry_source_count"] == 2
    assert run["selected_prompt_count"] == 1

    with (args.out / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        manifest_rows = list(csv.DictReader(handle))
    assert len(manifest_rows) == 1
    row = manifest_rows[0]
    assert row["source_group"] == "event_0"
    assert row["license_id"] == "CC-BY-4.0"
    assert row["object_class"] == "non_shahed_uav.class_0"
    assert row["review_status"] == "pending_visual_review"
    assert row["evaluation_role"] == "not_evaluation"
    assert row["bank_inclusion_authorized"] == "false"
    assert (args.out / row["mask_path"]).is_file()
    assert (args.out / row["overlay_path"]).is_file()
    assert (args.out / "contact_sheet.png").is_file()


@pytest.mark.parametrize("placement", ["at", "below", "above"])
def test_review_tool_refuses_frozen_output_before_model_load(
    tmp_path, monkeypatch, placement
):
    args = _tool_args(tmp_path)
    sandbox = args.repository_root / "data" / "open_assets" / "staging" / "sandbox"
    frozen = sandbox / "frozen"
    frozen.mkdir(parents=True)
    (frozen / "freeze.json").write_text("{}", encoding="utf-8")
    args.out = {
        "at": frozen,
        "below": frozen / "derived",
        "above": sandbox,
    }[placement]

    monkeypatch.setattr(
        staging_tool,
        "_resolve_cached_checkpoint",
        lambda _model: pytest.fail("model resolution started before output guard"),
    )
    with pytest.raises(OutputSafetyError, match="frozen"):
        staging_tool.stage(args)


def test_review_tool_refuses_live_baseline_and_nonstaging_outputs(tmp_path, monkeypatch):
    args = _tool_args(tmp_path)
    monkeypatch.setattr(
        staging_tool,
        "_resolve_cached_checkpoint",
        lambda _model: pytest.fail("model resolution started before output guard"),
    )

    args.out = args.repository_root / "data" / "bank_v1.npz"
    with pytest.raises(OutputSafetyError, match="immutable"):
        staging_tool.stage(args)

    args.out = args.repository_root / "data" / "evaluation" / "new"
    with pytest.raises(RuntimeError, match="must be under"):
        staging_tool.stage(args)


REVIEW_MANIFEST_FIELDS = (
    "segmentation_id",
    "asset_id",
    "mask_sha256",
    "review_status",
    "evaluation_role",
    "bank_inclusion_authorized",
)


def _review_fixture(
    tmp_path: Path,
) -> tuple[Path, Path, list[dict[str, str]], list[dict[str, str]]]:
    manifest_rows = [
        {
            "segmentation_id": "segmentation-first",
            "asset_id": "first",
            "mask_sha256": "a" * 64,
            "review_status": "pending_visual_review",
            "evaluation_role": "not_evaluation",
            "bank_inclusion_authorized": "false",
        },
        {
            "segmentation_id": "segmentation-second",
            "asset_id": "second",
            "mask_sha256": "b" * 64,
            "review_status": "pending_visual_review",
            "evaluation_role": "not_evaluation",
            "bank_inclusion_authorized": "false",
        },
    ]
    review_rows = [
        {
            "segmentation_id": "segmentation-second",
            "asset_id": "second",
            "mask_sha256": "b" * 64,
            "review_status": "diagnostic_only",
            "clean_full_planform": "false",
            "diagnostic_role": "occlusion_stress",
            "review_notes": "Useful partial outline, not a clean planform.",
            "evaluation_inclusion_authorized": "false",
            "bank_inclusion_authorized": "false",
        },
        {
            "segmentation_id": "segmentation-first",
            "asset_id": "first",
            "mask_sha256": "a" * 64,
            "review_status": "visual_pass",
            "clean_full_planform": "true",
            "diagnostic_role": "hard_confuser",
            "review_notes": "Complete exterior outline without support hardware.",
            "evaluation_inclusion_authorized": "false",
            "bank_inclusion_authorized": "false",
        },
    ]
    manifest = tmp_path / "manifest.csv"
    reviews = tmp_path / "reviews_v1.csv"
    _write_csv(manifest, REVIEW_MANIFEST_FIELDS, manifest_rows)
    _write_csv(reviews, REVIEW_LEDGER_FIELDS, review_rows)
    return manifest, reviews, manifest_rows, review_rows


def _write_csv(
    path: Path,
    fields: tuple[str, ...],
    rows: list[dict[str, str]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_review_ledger_binds_every_decision_and_returns_manifest_order(tmp_path):
    manifest, reviews, _, _ = _review_fixture(tmp_path)
    records = load_verified_review_ledger(reviews, manifest_csv=manifest)
    assert [record.segmentation_id for record in records] == [
        "segmentation-first",
        "segmentation-second",
    ]
    assert records[0].review_status == "visual_pass"
    assert records[0].clean_full_planform is True
    assert records[0].evaluation_inclusion_authorized is False
    assert records[0].bank_inclusion_authorized is False


def test_review_ledger_requires_exact_header_and_one_row_per_manifest(tmp_path):
    manifest, reviews, _, review_rows = _review_fixture(tmp_path)
    _write_csv(
        reviews,
        REVIEW_LEDGER_FIELDS + ("unexpected",),
        [{**row, "unexpected": "x"} for row in review_rows],
    )
    with pytest.raises(ValueError, match="columns must be exactly"):
        load_verified_review_ledger(reviews, manifest_csv=manifest)

    _write_csv(reviews, REVIEW_LEDGER_FIELDS, review_rows[:1])
    with pytest.raises(ValueError, match="exactly one review.*missing"):
        load_verified_review_ledger(reviews, manifest_csv=manifest)

    _write_csv(reviews, REVIEW_LEDGER_FIELDS, [review_rows[0], review_rows[0]])
    with pytest.raises(ValueError, match="duplicate review"):
        load_verified_review_ledger(reviews, manifest_csv=manifest)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("asset_id", "wrong-asset", "asset_id does not match"),
        ("mask_sha256", "0" * 64, "mask_sha256 does not match"),
        ("review_status", "accepted", "unsupported review_status"),
        ("clean_full_planform", "True", "lowercase true or false"),
        (
            "evaluation_inclusion_authorized",
            "true",
            "cannot authorize evaluation or bank",
        ),
        (
            "bank_inclusion_authorized",
            "true",
            "cannot authorize evaluation or bank",
        ),
    ],
)
def test_review_ledger_rejects_binding_status_and_boolean_changes(
    tmp_path, field, value, message
):
    manifest, reviews, _, review_rows = _review_fixture(tmp_path)
    review_rows[0][field] = value
    _write_csv(reviews, REVIEW_LEDGER_FIELDS, review_rows)
    with pytest.raises(ValueError, match=message):
        load_verified_review_ledger(reviews, manifest_csv=manifest)


def test_only_visual_pass_may_claim_a_clean_full_planform(tmp_path):
    manifest, reviews, _, review_rows = _review_fixture(tmp_path)
    review_rows[0]["clean_full_planform"] = "true"
    _write_csv(reviews, REVIEW_LEDGER_FIELDS, review_rows)
    with pytest.raises(ValueError, match="only visual_pass"):
        load_verified_review_ledger(reviews, manifest_csv=manifest)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("review_status", "visual_pass", "must remain pending"),
        ("evaluation_role", "accepted_clean", "outside evaluation"),
        ("bank_inclusion_authorized", "true", "cannot authorize bank"),
        ("bank_inclusion_authorized", "False", "lowercase true or false"),
    ],
)
def test_review_ledger_requires_manifest_to_remain_unpromoted(
    tmp_path, field, value, message
):
    manifest, reviews, manifest_rows, _ = _review_fixture(tmp_path)
    manifest_rows[0][field] = value
    _write_csv(manifest, REVIEW_MANIFEST_FIELDS, manifest_rows)
    with pytest.raises(ValueError, match=message):
        load_verified_review_ledger(reviews, manifest_csv=manifest)
