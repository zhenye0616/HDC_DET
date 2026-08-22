import csv
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path

import pytest

from hdc_det.positive_staging import (
    assert_review_only_output,
    load_candidate_sources,
    load_prompts,
    load_reserved_sources,
    publish_directory_transactionally,
    validate_indivisible_group_roles,
)


FIELDS = (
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


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sources(tmp_path: Path, *, crossed_group: bool = False) -> Path:
    candidate = b"candidate-original"
    heldout = b"heldout-original"
    (tmp_path / "candidate.jpg").write_bytes(candidate)
    (tmp_path / "heldout.jpg").write_bytes(heldout)
    rows = [
        {
            "asset_id": "candidate",
            "local_filename": "candidate.jpg",
            "sha256": _sha(candidate),
            "width": 100,
            "height": 80,
            "source_group": "shared" if crossed_group else "candidate-event",
            "reserved_split": "candidate_bank",
            "identity_confidence": "high",
            "physical_status": "display",
            "view_aspect": "planform",
            "license_id": "CC-BY-4.0",
            "landing_url": "https://example.test/candidate",
        },
        {
            "asset_id": "heldout",
            "local_filename": "heldout.jpg",
            "sha256": _sha(heldout),
            "width": 100,
            "height": 80,
            "source_group": "shared" if crossed_group else "heldout-event",
            "reserved_split": "held_out",
            "identity_confidence": "high",
            "physical_status": "field",
            "view_aspect": "oblique",
            "license_id": "CC-BY-4.0",
            "landing_url": "https://example.test/heldout",
        },
    ]
    path = tmp_path / "provenance.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _prompts(path: Path, asset_id: str = "candidate") -> Path:
    payload = {
        "schema_version": 1,
        "target_identity": "shahed-136",
        "prompts": [
            {
                "asset_id": asset_id,
                "bbox_xyxy": [1, 2, 90, 70],
                "positive_points": [[20, 20]],
                "negative_points": [[5, 5]],
                "selected_mask_index": 1,
                "intended_use": "display_candidate",
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_loader_verifies_all_bytes_but_returns_only_candidate_split(tmp_path):
    provenance = _sources(tmp_path)
    records = load_candidate_sources(provenance, source_root=tmp_path)
    assert [record.asset_id for record in records] == ["candidate"]

    (tmp_path / "heldout.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="source bytes do not match"):
        load_candidate_sources(provenance, source_root=tmp_path)


def test_loader_rejects_source_group_crossing_reservations(tmp_path):
    provenance = _sources(tmp_path, crossed_group=True)
    with pytest.raises(ValueError, match="crosses splits"):
        load_candidate_sources(provenance, source_root=tmp_path)


def test_prompts_are_exactly_candidate_only(tmp_path):
    sources = load_candidate_sources(_sources(tmp_path), source_root=tmp_path)
    prompts = load_prompts(_prompts(tmp_path / "prompts.json"), sources)
    assert prompts[0].selected_mask_index == 1

    with pytest.raises(ValueError, match="not in the selected reserved split"):
        load_prompts(_prompts(tmp_path / "heldout-prompts.json", "heldout"), sources)


def test_explicit_heldout_loader_never_returns_candidate_rows(tmp_path):
    records = load_reserved_sources(
        _sources(tmp_path), reserved_split="held_out", source_root=tmp_path
    )
    assert [record.asset_id for record in records] == ["heldout"]


def test_heldout_source_group_cannot_cross_review_roles(tmp_path):
    first = load_reserved_sources(
        _sources(tmp_path), reserved_split="held_out", source_root=tmp_path
    )[0]
    second = replace(
        first,
        asset_id="heldout-second",
        source_group=first.source_group.upper(),
    )
    with pytest.raises(ValueError, match="cannot cross evaluation roles"):
        validate_indivisible_group_roles(
            (first, second),
            {
                first.asset_id: "heldout_eval_pass",
                second.asset_id: "diagnostic_only_damaged",
            },
        )


def test_output_guard_rejects_live_source_eval_and_frozen_paths(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "data" / "open_assets" / "sources"
    source.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="overwrite"):
        assert_review_only_output(source, source_root=source, repository_root=repo)
    with pytest.raises(RuntimeError, match="ancestor"):
        assert_review_only_output(
            source.parent,
            source_root=source,
            repository_root=repo,
        )
    with pytest.raises(RuntimeError, match="protected"):
        assert_review_only_output(
            repo / "data" / "evaluation" / "new",
            source_root=source,
            repository_root=repo,
        )
    frozen = repo / "frozen"
    frozen.mkdir()
    (frozen / "freeze.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="frozen"):
        assert_review_only_output(
            frozen / "derived", source_root=source, repository_root=repo
        )


def _transaction_debris(parent: Path, name: str) -> list[Path]:
    return sorted(parent.glob(f".{name}.tmp-*") ) + sorted(
        parent.glob(f".{name}.backup-*")
    )


def test_transaction_refuses_nonempty_destination_without_overwrite(tmp_path):
    destination = tmp_path / "published"
    destination.mkdir()
    (destination / "old.txt").write_text("old", encoding="utf-8")
    built = False

    def build(_temporary: Path) -> None:
        nonlocal built
        built = True

    with pytest.raises(RuntimeError, match="non-empty"):
        publish_directory_transactionally(
            destination,
            overwrite=False,
            build=build,
            validate=lambda _path: None,
        )
    assert built is False
    assert (destination / "old.txt").read_text(encoding="utf-8") == "old"
    assert _transaction_debris(tmp_path, destination.name) == []


def test_transaction_success_replaces_whole_tree_without_stale_files(tmp_path):
    destination = tmp_path / "published"
    destination.mkdir()
    (destination / "stale.txt").write_text("stale", encoding="utf-8")

    def build(temporary: Path) -> None:
        (temporary / "complete.txt").write_text("complete", encoding="utf-8")

    publish_directory_transactionally(
        destination,
        overwrite=True,
        build=build,
        validate=lambda path: (path / "complete.txt").read_text(encoding="utf-8"),
    )
    assert {path.name for path in destination.iterdir()} == {"complete.txt"}
    assert _transaction_debris(tmp_path, destination.name) == []


@pytest.mark.parametrize("failure_phase", ["build", "validate"])
def test_transaction_failure_leaves_previous_tree_unchanged(tmp_path, failure_phase):
    destination = tmp_path / "published"
    destination.mkdir()
    (destination / "old.txt").write_text("old", encoding="utf-8")

    def build(temporary: Path) -> None:
        (temporary / "partial.txt").write_text("partial", encoding="utf-8")
        if failure_phase == "build":
            raise RuntimeError("injected build failure")

    def validate(_temporary: Path) -> None:
        if failure_phase == "validate":
            raise RuntimeError("injected validation failure")

    expected = "injected build failure" if failure_phase == "build" else "injected validation failure"
    with pytest.raises(RuntimeError, match=expected):
        publish_directory_transactionally(
            destination,
            overwrite=True,
            build=build,
            validate=validate,
        )
    assert {path.name for path in destination.iterdir()} == {"old.txt"}
    assert (destination / "old.txt").read_text(encoding="utf-8") == "old"
    assert _transaction_debris(tmp_path, destination.name) == []


def test_transaction_publish_failure_rolls_back_previous_tree(tmp_path):
    destination = tmp_path / "published"
    destination.mkdir()
    (destination / "old.txt").write_text("old", encoding="utf-8")
    calls = 0

    def injected_replace(source, target) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected atomic publish failure")
        os.replace(source, target)

    def build(temporary: Path) -> None:
        (temporary / "new.txt").write_text("new", encoding="utf-8")

    with pytest.raises(OSError, match="injected atomic publish failure"):
        publish_directory_transactionally(
            destination,
            overwrite=True,
            build=build,
            validate=lambda _path: None,
            _replace=injected_replace,
        )
    assert calls == 3
    assert {path.name for path in destination.iterdir()} == {"old.txt"}
    assert (destination / "old.txt").read_text(encoding="utf-8") == "old"
    assert _transaction_debris(tmp_path, destination.name) == []
