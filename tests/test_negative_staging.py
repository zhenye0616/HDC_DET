import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from hdc_det.negative_staging import (
    ACQUISITION_MANIFEST_NAME,
    FrameCandidate,
    HALMSTAD_LOCAL_SOURCE_GROUP,
    HALMSTAD_SK678387_SOURCE_GROUP,
    assert_safe_staging_output,
    bbox_xywh_to_xyxy,
    candidate_frame_indices,
    halmstad_source_group,
    load_pinned_acquisition,
    load_halmstad_boxes,
    select_diverse_candidates,
    sha256_file,
)
from tools.stage_halmstad_negatives import (
    MANIFEST_FIELDS,
    _publish_stage_tree,
    _quality_fields,
)


_TEST_COMMIT = "1" * 40


def _write_test_acquisition(source: Path) -> Path:
    source.mkdir(parents=True)
    files = {
        "V_AIRPLANE_001.mp4": (b"video-bytes", "video"),
        "V_AIRPLANE_001_LABELS.mat": (b"label-bytes", "label"),
        "LICENSE": (b"CC0", "license"),
        "README.md": (b"read me", "documentation"),
    }
    rows = []
    for name, (content, role) in files.items():
        path = source / name
        path.write_bytes(content)
        rows.append({"path": name, "sha256": sha256_file(path), "role": role})
    manifest = source / ACQUISITION_MANIFEST_NAME
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset": "test Halmstad snapshot",
                "source_url": f"https://example.test/repo/tree/{_TEST_COMMIT}",
                "source_commit": _TEST_COMMIT,
                "license": "CC0-1.0",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "files": rows,
            }
        ),
        encoding="utf-8",
    )
    return manifest


def _candidate(
    name: str,
    *,
    group: str,
    frame: int,
    width: float,
    height: float,
    sensor: str = "rgb",
) -> FrameCandidate:
    video = Path(f"/{name}.mp4")
    return FrameCandidate(
        video_path=video,
        label_path=video.with_name(f"{name}_LABELS.mat"),
        video_name=video.name,
        sensor=sensor,
        source_group=group,
        source_group_rule="test-rule",
        frame_index=frame,
        frame_count=100,
        frame_width=640,
        frame_height=512,
        bbox_xywh=(10.0, 20.0, width, height),
    )


def test_halmstad_source_group_fails_closed_for_blank_provenance():
    assert halmstad_source_group("V_AIRPLANE_038.mp4")[0] == (
        HALMSTAD_SK678387_SOURCE_GROUP
    )
    assert halmstad_source_group("V_AIRPLANE_048.mp4")[0] == (
        HALMSTAD_SK678387_SOURCE_GROUP
    )
    assert halmstad_source_group("V_AIRPLANE_049.mp4")[0] == (
        HALMSTAD_LOCAL_SOURCE_GROUP
    )
    assert halmstad_source_group("IR_AIRPLANE_038.mp4")[0] == (
        HALMSTAD_LOCAL_SOURCE_GROUP
    )
    with pytest.raises(ValueError, match="not a Halmstad AIRPLANE"):
        halmstad_source_group("V_DRONE_038.mp4")


def test_bbox_conversion_clips_to_frame_and_rejects_outside_box():
    assert bbox_xywh_to_xyxy(
        (-2.0, 4.0, 12.0, 20.0), image_width=100, image_height=80
    ) == (0.0, 4.0, 10.0, 24.0)
    with pytest.raises(ValueError, match="outside"):
        bbox_xywh_to_xyxy(
            (120.0, 4.0, 12.0, 20.0), image_width=100, image_height=80
        )


def test_candidate_indices_include_temporal_and_geometry_extrema():
    boxes = [
        (0.0, 0.0, 20.0 + index, 10.0 + (index % 3))
        for index in range(20)
    ]
    indices = candidate_frame_indices(boxes, temporal_quantiles=(0.0, 0.5, 1.0))
    assert {0, 10, 19}.issubset(indices)
    assert indices == tuple(sorted(set(indices)))


def test_halmstad_mat_wrapper_preserves_missing_frames_and_validates_boxes(
    monkeypatch,
):
    fake = SimpleNamespace(
        load_groundtruth=lambda _: [None, (1, 2, 30, 10), [3.5, 4, 9, 8]]
    )
    monkeypatch.setitem(sys.modules, "mcos_decoder", fake)
    assert load_halmstad_boxes("labels.mat") == (
        None,
        (1.0, 2.0, 30.0, 10.0),
        (3.5, 4.0, 9.0, 8.0),
    )

    fake.load_groundtruth = lambda _: [(1, 2, 0, 10)]
    with pytest.raises(ValueError, match="non-positive bbox"):
        load_halmstad_boxes("labels.mat")


def test_diverse_selection_is_deterministic_and_honors_both_caps():
    candidates = []
    for video_index in range(5):
        for frame, scale in ((10, 20.0), (80, 70.0)):
            candidates.append(
                _candidate(
                    f"V_AIRPLANE_{video_index:03d}",
                    group="group-a",
                    frame=frame,
                    width=scale * (1.0 + video_index * 0.3),
                    height=scale,
                    sensor="ir" if video_index % 2 else "rgb",
                )
            )
    for video_index in range(3):
        candidates.append(
            _candidate(
                f"V_AIRPLANE_{video_index + 100:03d}",
                group="group-b",
                frame=50,
                width=40.0 + video_index,
                height=20.0,
            )
        )

    first = select_diverse_candidates(
        candidates, max_per_source_group=3, max_per_video=1
    )
    second = select_diverse_candidates(
        reversed(candidates), max_per_source_group=3, max_per_video=1
    )
    assert [item.stable_id for item in first] == [item.stable_id for item in second]

    group_counts: dict[str, int] = {}
    video_counts: dict[str, int] = {}
    for item in first:
        group_counts[item.source_group] = group_counts.get(item.source_group, 0) + 1
        video_counts[item.video_name] = video_counts.get(item.video_name, 0) + 1
    assert all(count <= 3 for count in group_counts.values())
    assert all(count <= 1 for count in video_counts.values())
    assert group_counts == {"group-a": 3, "group-b": 3}


def test_diverse_selection_drops_native_boxes_below_quality_floor():
    selected = select_diverse_candidates(
        [
            _candidate(
                "V_AIRPLANE_001", group="group", frame=1, width=10, height=8
            ),
            _candidate(
                "V_AIRPLANE_002", group="group", frame=1, width=30, height=20
            ),
        ],
        min_longest_side=16,
    )
    assert [item.video_name for item in selected] == ["V_AIRPLANE_002.mp4"]


def test_staging_exposes_shape_information_without_an_acceptance_hint():
    mask = np.zeros((20, 20), dtype=bool)
    mask[4:16, 4:16] = True

    fields = _quality_fields(mask)
    expected = {
        "mask_largest_component_boundary_pixel_count",
        "mask_largest_component_boundary_fraction",
        "mask_largest_component_boundary_complexity",
        "mask_largest_component_convex_hull_area",
        "mask_largest_component_solidity",
    }

    assert expected.issubset(MANIFEST_FIELDS)
    assert expected.issubset(fields)
    assert fields["mask_largest_component_boundary_pixel_count"] == 44
    assert fields["mask_largest_component_solidity"] == "1.000000"
    assert not any("low_information" in field for field in fields)


def test_pinned_acquisition_verifies_identity_inventory_and_every_file(tmp_path):
    source = tmp_path / "source"
    manifest = _write_test_acquisition(source)

    acquisition = load_pinned_acquisition(source)

    assert acquisition.manifest_path == manifest
    assert acquisition.manifest_sha256 == sha256_file(manifest)
    assert acquisition.source_commit == _TEST_COMMIT
    assert acquisition.license_id == "CC0-1.0"
    assert {item.relative_path for item in acquisition.files_with_role("video")} == {
        "V_AIRPLANE_001.mp4"
    }

    (source / "V_AIRPLANE_001.mp4").write_bytes(b"replaced-video")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_pinned_acquisition(source)


def test_pinned_acquisition_manifest_is_required(tmp_path):
    source = tmp_path / "source"
    source.mkdir()

    with pytest.raises(RuntimeError, match="missing required pinned"):
        load_pinned_acquisition(source)


def test_pinned_acquisition_rejects_unlisted_source_file(tmp_path):
    source = tmp_path / "source"
    _write_test_acquisition(source)
    (source / "untracked.txt").write_text("not pinned", encoding="utf-8")

    with pytest.raises(ValueError, match="inventory mismatch"):
        load_pinned_acquisition(source)


def test_staging_output_guard_rejects_frozen_ancestor_and_nested_corpus(tmp_path):
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "freeze.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="frozen corpus marker"):
        assert_safe_staging_output(frozen / "derived" / "negatives")

    parent = tmp_path / "would_replace"
    nested = parent / "benchmark"
    nested.mkdir(parents=True)
    (nested / "freeze.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="contains frozen corpus"):
        assert_safe_staging_output(parent)

    staged = tmp_path / "completed-build"
    staged.mkdir()
    (staged / "manifest.csv").write_text("complete", encoding="utf-8")
    with pytest.raises(RuntimeError, match="frozen corpus marker"):
        _publish_stage_tree(staged, frozen / "derived", overwrite=True)
    assert staged.is_dir()


def test_atomic_publish_restores_old_output_if_commit_fails(tmp_path, monkeypatch):
    out = tmp_path / "derived"
    staged = tmp_path / ".derived.build-test"
    out.mkdir()
    staged.mkdir()
    (out / "marker.txt").write_text("old", encoding="utf-8")
    (staged / "marker.txt").write_text("new", encoding="utf-8")

    real_replace = os.replace
    calls = 0

    def fail_new_publish(source, destination):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated publish failure")
        real_replace(source, destination)

    monkeypatch.setattr("tools.stage_halmstad_negatives.os.replace", fail_new_publish)
    with pytest.raises(OSError, match="simulated publish failure"):
        _publish_stage_tree(staged, out, overwrite=True)

    assert (out / "marker.txt").read_text(encoding="utf-8") == "old"
    assert (staged / "marker.txt").read_text(encoding="utf-8") == "new"


def test_atomic_publish_replaces_old_output_only_after_tree_is_complete(tmp_path):
    out = tmp_path / "derived"
    staged = tmp_path / ".derived.build-test"
    out.mkdir()
    staged.mkdir()
    (out / "marker.txt").write_text("old", encoding="utf-8")
    (staged / "manifest.csv").write_text("complete", encoding="utf-8")

    _publish_stage_tree(staged, out, overwrite=True)

    assert not staged.exists()
    assert not (out / "marker.txt").exists()
    assert (out / "manifest.csv").read_text(encoding="utf-8") == "complete"
