import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

import tools.stage_commons_positive_masks as staging_tool
from hdc_det.output_safety import OutputSafetyError


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _args(tmp_path: Path) -> argparse.Namespace:
    repository = tmp_path / "repo"
    source = repository / "data" / "open_assets" / "commons"
    source.mkdir(parents=True)
    image_path = source / "candidate.jpg"
    Image.fromarray(np.full((32, 32, 3), 127, dtype=np.uint8)).save(image_path)
    provenance = source / "provenance.csv"
    fields = (
        "asset_id",
        "local_filename",
        "sha256",
        "width",
        "height",
        "source_group",
        "reserved_split",
        "identity_confidence",
        "physical_status",
        "view_aspect",
        "license_id",
        "landing_url",
    )
    with provenance.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "asset_id": "candidate",
                "local_filename": image_path.name,
                "sha256": _sha(image_path),
                "width": 32,
                "height": 32,
                "source_group": "event-candidate",
                "reserved_split": "candidate_bank",
                "identity_confidence": "high",
                "physical_status": "display",
                "view_aspect": "planform",
                "license_id": "CC-BY-4.0",
                "landing_url": "https://example.test/candidate",
            }
        )
    prompts = source / "prompts.json"
    prompts.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "target_identity": "shahed-136",
                "prompts": [
                    {
                        "asset_id": "candidate",
                        "bbox_xyxy": [1, 1, 31, 31],
                        "positive_points": [[16, 16]],
                        "negative_points": [[2, 2]],
                        "selected_mask_index": 1,
                        "intended_use": "display_candidate",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return argparse.Namespace(
        repository_root=repository,
        mode="candidate_staging",
        source_root=source,
        provenance=provenance,
        prompts=prompts,
        reviews=None,
        out=source / "derived",
        model="cached-test-model",
        device="cpu",
        overwrite=False,
    )


def _tree_bytes(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _tree_state(root: Path) -> tuple[tuple[str, ...], dict[str, bytes]]:
    directories = tuple(
        str(path.relative_to(root))
        for path in sorted(root.rglob("*"))
        if path.is_dir()
    )
    return directories, _tree_bytes(root)


def test_stage_allows_source_derived_child_and_transaction_rolls_back_failure(
    tmp_path, monkeypatch
):
    args = _args(tmp_path)
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setattr(
        staging_tool,
        "_resolve_cached_checkpoint",
        lambda _model: ("test-revision", checkpoint),
    )
    monkeypatch.setattr(staging_tool, "_load_predictor", lambda *_args: object())

    def segment(_predictor, image, prompt):
        masks = np.zeros((3, *image.shape[:2]), dtype=bool)
        masks[0, 9:23, 9:23] = True
        masks[1, 7:25, 7:25] = True
        masks[2, 5:27, 5:27] = True
        return masks, np.asarray([0.2, 0.9, 0.3]), int(prompt.selected_mask_index)

    monkeypatch.setattr(staging_tool, "_segment", segment)
    staging_tool.stage(args)
    assert (args.out / "run.json").is_file()

    (args.out / "stale.txt").write_text("stale", encoding="utf-8")
    args.overwrite = True
    staging_tool.stage(args)
    assert not (args.out / "stale.txt").exists()
    published = _tree_bytes(args.out)

    def fail_segment(*_args):
        raise RuntimeError("injected inference failure")

    monkeypatch.setattr(staging_tool, "_segment", fail_segment)
    with pytest.raises(RuntimeError, match="injected inference failure"):
        staging_tool.stage(args)
    assert _tree_bytes(args.out) == published
    assert list(args.out.parent.glob(f".{args.out.name}.tmp-*")) == []
    assert list(args.out.parent.glob(f".{args.out.name}.backup-*")) == []


@pytest.mark.parametrize("placement", ["at", "below", "above"])
def test_stage_shared_guard_refuses_freeze_marker_without_mutation(
    tmp_path, monkeypatch, placement
):
    args = _args(tmp_path)
    sandbox = args.repository_root / "guard-sandbox"
    frozen = sandbox / "frozen"
    frozen.mkdir(parents=True)
    (frozen / "freeze.json").write_text("{}", encoding="utf-8")
    args.out = {
        "at": frozen,
        "below": frozen / "derived",
        "above": sandbox,
    }[placement]
    before = _tree_state(args.repository_root)

    def build_started(_model):  # pragma: no cover - proves guard ordering
        pytest.fail("model/build work started before shared output guard")

    monkeypatch.setattr(staging_tool, "_resolve_cached_checkpoint", build_started)
    with pytest.raises(OutputSafetyError, match="frozen"):
        staging_tool.stage(args)

    assert _tree_state(args.repository_root) == before
    assert list(args.out.parent.glob(f".{args.out.name}.tmp-*")) == []
    assert list(args.out.parent.glob(f".{args.out.name}.backup-*")) == []


@pytest.mark.parametrize(
    "protected_name",
    [
        "source",
        "source_ancestor",
        "source_original",
        "provenance",
        "prompts",
        "reviews",
    ],
)
def test_stage_shared_guard_protects_every_input_before_build(
    tmp_path, monkeypatch, protected_name
):
    args = _args(tmp_path)
    reviews = args.source_root / "reviews.csv"
    reviews.write_text(
        "asset_id,review_status,review_notes,reviewer,reviewed_utc\n",
        encoding="utf-8",
    )
    args.reviews = reviews
    source_original = args.source_root / "candidate.jpg"
    args.out = {
        "source": args.source_root,
        "source_ancestor": args.source_root.parent,
        "source_original": source_original,
        "provenance": args.provenance,
        "prompts": args.prompts,
        "reviews": reviews,
    }[protected_name]
    before = _tree_state(args.repository_root)

    monkeypatch.setattr(
        staging_tool,
        "_resolve_cached_checkpoint",
        lambda _model: pytest.fail("build started before protected-input guard"),
    )
    with pytest.raises(OutputSafetyError, match="protected immutable artifact"):
        staging_tool.stage(args)
    assert _tree_state(args.repository_root) == before
