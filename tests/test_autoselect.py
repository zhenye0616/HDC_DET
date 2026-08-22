import threading
from types import SimpleNamespace

import numpy as np
import pytest

from hdc_det import autoselect


def _records(scores, indices=None):
    indices = list(range(len(scores))) if indices is None else list(indices)
    rows = []
    for index, score in zip(indices, scores):
        record = {"index": index, "bbox": None, "area": 0}
        if score is not None:
            record.update(score=score, verdict="MATCH_LOOSE")
        rows.append(record)
    return rows


def test_support_floor_matches_four_of_seven_rule():
    scores = [0.9, 0.8, 0.7, 0.6, 0.1, None, 0.2]
    assert autoselect.support_floor(scores) == pytest.approx(0.6)
    assert autoselect.support_floor([0.9, None, 0.8]) == -1.0


def test_select_seed_candidate_uses_sustained_hdc_not_motion_rank(monkeypatch):
    proposals = [
        {"row": 1, "box": [1, 0, 2, 1], "confidence": 0.9},
        {"row": 2, "box": [2, 0, 3, 1], "confidence": 0.8},
        {"row": 3, "box": [3, 0, 4, 1], "confidence": 0.2},
    ]
    by_x = {
        1: [0.48, 0.49, 0.47, 0.50, 0.48, 0.49, 0.48],
        2: [0.90, None, None, None, None, None, None],
        3: [0.65, 0.66, 0.64, 0.67, 0.63, 0.62, 0.61],
    }
    frames = [
        (100 + row * 5, np.zeros((2, 2, 3), dtype=np.uint8))
        for row in range(12)
    ]
    calls = []

    def fake_segment(frames, box, bank, predictor, *, seed_frame):
        source_indices = [index for index, _rgb in frames]
        calls.append((box, seed_frame, source_indices))
        return _records(by_x[box[0]], source_indices)

    monkeypatch.setattr(autoselect, "segment_and_match", fake_segment)
    selected = autoselect.select_seed_candidate(
        frames,
        proposals,
        object(),
        object(),
        generate_lock=threading.Lock(),
    )

    assert calls == [
        ([1, 0, 2, 1], 0, [105, 110, 115, 120, 125, 130, 135]),
        ([2, 0, 3, 1], 0, [110, 115, 120, 125, 130, 135, 140]),
        ([3, 0, 4, 1], 0, [115, 120, 125, 130, 135, 140, 145]),
    ]
    assert selected["selected"] is True
    assert selected["requires_full_run"] is True
    assert selected["rank"] == 3
    assert selected["proposal"] == proposals[2]
    assert selected["records"] is None
    assert [r["index"] for r in selected["preview_records"]] == [
        115, 120, 125, 130, 135, 140, 145
    ]
    assert selected["summary"]["support_floor"] == 0.64
    assert selected["summary"]["support_floor_4_of_7"] == 0.64
    assert len(selected["candidates"]) == 3


def test_select_seed_candidate_requires_a_proposal():
    with pytest.raises(ValueError, match="at least one proposal"):
        autoselect.select_seed_candidate([], [], object(), object())


def test_candidate_preview_is_not_streamed_or_returned_as_final_track(
    monkeypatch,
):
    frames = [
        (index * 3, np.zeros((2, 2, 3), dtype=np.uint8))
        for index in range(10)
    ]
    proposal = {"row": 0, "box": [0, 0, 1, 1], "confidence": 0.5}

    def fake_segment(frames_arg, box, bank, predictor, *, seed_frame):
        return _records(
            [0.7, 0.71, 0.72, 0.73, 0.2, 0.2, 0.2],
            [index for index, _rgb in frames_arg],
        )

    monkeypatch.setattr(autoselect, "segment_and_match", fake_segment)
    selected = autoselect.select_seed_candidate(
        frames, [proposal], object(), object()
    )
    assert selected["selected"] is True
    assert selected["rank"] == 1
    assert selected["records"] is None
    assert selected["requires_full_run"] is True
    assert len(selected["preview_records"]) == autoselect.WINDOW

    with pytest.raises(ValueError, match="cannot stream"):
        autoselect.select_seed_candidate(
            frames, [proposal], object(), object(),
            on_frame=lambda *_args: None,
        )


def test_selection_abstains_when_no_preview_meets_safe_support(monkeypatch):
    frames = [
        (index, np.zeros((2, 2, 3), dtype=np.uint8))
        for index in range(7)
    ]
    proposals = [
        {"row": 0, "box": [0, 0, 1, 1], "confidence": 0.9},
        {"row": 0, "box": [1, 0, 2, 1], "confidence": 0.8},
    ]

    def fake_segment(frames_arg, box, bank, predictor, *, seed_frame):
        score = 0.59 if box[0] == 0 else 0.58
        return _records(
            [score] * len(frames_arg),
            [index for index, _rgb in frames_arg],
        )

    monkeypatch.setattr(autoselect, "segment_and_match", fake_segment)
    selected = autoselect.select_seed_candidate(
        frames, proposals, object(), object()
    )

    assert selected["selected"] is False
    assert selected["abstained"] is True
    assert selected["reason"] == "no_candidate_met_safe_support"
    assert selected["proposal"] is None
    assert selected["records"] is None
    assert selected["preview_records"] == []
    assert selected["requires_full_run"] is False
    assert selected["best_candidate"]["support_floor"] == 0.59
    assert len(selected["candidates"]) == 2


def test_active_rule_drives_preview_qualification(monkeypatch):
    frames = [
        (50 + index, np.zeros((2, 2, 3), dtype=np.uint8))
        for index in range(7)
    ]
    proposal = {"row": 0, "box": [0, 0, 1, 1], "confidence": 0.5}

    def fake_segment(frames_arg, box, bank, predictor, *, seed_frame):
        return _records(
            [0.64] * len(frames_arg),
            [index for index, _rgb in frames_arg],
        )

    monkeypatch.setattr(autoselect, "segment_and_match", fake_segment)
    strict_rule = SimpleNamespace(
        threshold=0.65, window_observations=7, min_hits=4
    )
    selected = autoselect.select_seed_candidate(
        frames, [proposal], object(), object(), rule=strict_rule
    )

    assert selected["selected"] is False
    assert selected["selection_policy"]["safe_threshold"] == 0.65
    assert selected["best_candidate"]["safe_hits"] == 0

    selected = autoselect.select_seed_candidate(
        frames,
        [proposal],
        object(),
        object(),
        rule=strict_rule,
        policy={"safe_threshold": 0.63},
    )
    assert selected["selected"] is True
    assert selected["selection_policy"]["safe_threshold"] == 0.63


def test_selection_applies_runtime_mask_quality_policy(monkeypatch):
    frames = [
        (index, np.zeros((2, 2, 3), dtype=np.uint8))
        for index in range(7)
    ]
    proposals = [
        {"row": 0, "box": [0, 0, 1, 1], "confidence": 0.9},
        {"row": 0, "box": [1, 0, 2, 1], "confidence": 0.5},
    ]

    def fake_segment(frames_arg, box, bank, predictor, *, seed_frame):
        side = 10 if box[0] == 0 else 24
        rows = _records(
            [0.8] * len(frames_arg),
            [index for index, _rgb in frames_arg],
        )
        for row in rows:
            row["bbox"] = [0, 0, side, side]
            row["quality"] = {
                "bbox_longest_side": side,
                "largest_component_fraction": 0.95,
            }
        return rows

    monkeypatch.setattr(autoselect, "segment_and_match", fake_segment)
    selected = autoselect.select_seed_candidate(
        frames,
        proposals,
        object(),
        object(),
        policy={
            "min_bbox_longest_side": 16,
            "min_largest_component_fraction": 0.9,
        },
    )

    assert selected["selected"] is True
    assert selected["rank"] == 2
    assert selected["candidates"][0]["valid_scores"] == 0
    assert selected["candidates"][0]["quality_miss_frames"] == 7
    assert selected["candidates"][1]["valid_scores"] == 7
