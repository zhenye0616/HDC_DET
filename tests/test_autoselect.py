import threading

import numpy as np
import pytest

from hdc_det import autoselect


def _records(scores):
    rows = []
    for index, score in enumerate(scores):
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
    calls = []

    def fake_segment(frames, box, bank, predictor, *, seed_frame):
        calls.append((box, seed_frame))
        return _records(by_x[box[0]])

    monkeypatch.setattr(autoselect, "segment_and_match", fake_segment)
    selected = autoselect.select_seed_candidate(
        [(0, np.zeros((2, 2, 3), dtype=np.uint8))],
        proposals,
        object(),
        object(),
        generate_lock=threading.Lock(),
    )

    assert len(calls) == 3
    assert selected["rank"] == 3
    assert selected["proposal"] == proposals[2]
    assert selected["summary"]["support_floor_4_of_7"] == 0.64
    assert len(selected["candidates"]) == 3


def test_select_seed_candidate_requires_a_proposal():
    with pytest.raises(ValueError, match="at least one proposal"):
        autoselect.select_seed_candidate([], [], object(), object())

