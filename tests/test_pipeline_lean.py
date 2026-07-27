"""Dependency-free unit tests for the leaned segment_and_match pipeline.

No torch model and no network: a FakeVideoPredictor scripts the propagation
logits and a FakeBank scripts the verdict, so the test exercises the pure
control flow (staging, area gate, bank query, per-frame callback, record
shape) of hdc_det.pipeline.segment_and_match.
"""
import threading

import numpy as np

from hdc_det.evalcore import MIN_AREA, MAX_FRAC
from hdc_det.pipeline import segment_and_match

H = W = 64
FRAME_AREA = H * W
CEILING = MAX_FRAC * FRAME_AREA  # 2048 for a 64x64 frame

# Source indices are deliberately not 0..N-1 so the row->source mapping is tested.
SOURCE_INDICES = [5, 6, 7, 8]
SEED_BOX = [10, 10, 20, 20]


def _mask_logits(spec):
    """spec is None (empty) or (y0, y1, x0, x1); returns an indexable logits obj."""
    arr = np.zeros((H, W), dtype=np.float32)
    if spec is not None:
        y0, y1, x0, x1 = spec
        arr[y0:y1, x0:x1] = 5.0
    return [arr]  # logits[0] -> 2D ndarray, no .cpu() needed


# Per-frame mask specs, aligned to SOURCE_INDICES:
#   row 0 (src 5): 10x10 block -> area 100, inside [MIN_AREA, CEILING]
#   row 1 (src 6): whole frame -> area 4096, above CEILING
#   row 2 (src 7): empty       -> area 0, below MIN_AREA
#   row 3 (src 8): 10x10 block -> area 100, inside gate again
FRAME_SPECS = [
    (10, 20, 10, 20),
    (0, H, 0, W),
    None,
    (30, 40, 30, 40),
]
IN_RANGE_ROWS = [0, 3]


class FakeVideoPredictor:
    """Scripts init_state / add_new_points_or_box / propagate_in_video."""

    def __init__(self, specs):
        self._specs = specs
        self.init_calls = []
        self.box_calls = []  # (frame_idx, obj_id, box)
        self.reset_calls = []

    def init_state(self, video_path=None, **kw):
        self.init_calls.append((video_path, kw))
        return {"video_path": video_path}

    def add_new_points_or_box(self, state, frame_idx, obj_id, box):
        self.box_calls.append((frame_idx, obj_id, np.asarray(box)))

    def propagate_in_video(self, state):
        for row, spec in enumerate(self._specs):
            yield row, [1], _mask_logits(spec)

    def reset_state(self, state):
        self.reset_calls.append(state)


class FakeBank:
    """Scripts a fixed strict verdict and counts query calls."""

    def __init__(self):
        self.calls = 0
        self.areas = []

    def query(self, mask):
        self.calls += 1
        self.areas.append(int(mask.sum()))
        return (0.83, "MATCH_STRICT", (10.0, 0.0, 0.0))


def _frames():
    return [(idx, np.zeros((H, W, 3), dtype=np.uint8)) for idx in SOURCE_INDICES]


def _run(generate_lock=None):
    frames = _frames()
    predictor = FakeVideoPredictor(FRAME_SPECS)
    bank = FakeBank()
    on_frame_calls = []  # (record, rgb)

    def on_frame(rec, rgb):
        on_frame_calls.append((rec, rgb))

    records = segment_and_match(
        frames, SEED_BOX, bank, predictor,
        on_frame=on_frame, generate_lock=generate_lock)
    return frames, predictor, bank, on_frame_calls, records


def test_seed_box_added_once_on_seed_frame():
    _, predictor, _, _, _ = _run()
    assert len(predictor.box_calls) == 1
    frame_idx, obj_id, box = predictor.box_calls[0]
    assert frame_idx == 0  # default seed_frame
    assert obj_id == 1
    assert np.array_equal(box, np.asarray(SEED_BOX, dtype=np.float32))
    assert len(predictor.reset_calls) == 1


def test_in_range_mask_yields_full_matched_record():
    _, _, bank, _, records = _run()
    rec = records[0]  # row 0, source index 5, area 100
    assert rec["index"] == 5
    assert rec["track_id"] == 1
    assert rec["track_alive"] is True
    assert rec["area"] == 100
    assert rec["bbox"] == [10, 10, 10, 10]  # x, y, w, h of the 10x10 block
    assert rec["quality"]["bbox_longest_side"] == 10
    assert rec["quality"]["largest_component_fraction"] == 1.0
    assert rec["score"] == 0.83
    assert rec["verdict"] == "MATCH_STRICT"
    assert rec["pose"] == [10.0, 0.0, 0.0]
    assert isinstance(rec["polygon"], list) and rec["polygon"]
    # bank.query ran for both in-range rows (0 and 3), never for the others.
    assert bank.calls == len(IN_RANGE_ROWS)
    assert all(MIN_AREA <= a <= CEILING for a in bank.areas)


def test_oversized_mask_is_gated_out_without_bank_query():
    _, _, bank, _, records = _run()
    rec = records[1]  # row 1, source index 6, area 4096 > CEILING
    assert rec["index"] == 6
    assert rec["area"] == FRAME_AREA
    assert rec["bbox"] is None
    assert rec["track_alive"] is False
    assert "verdict" not in rec
    assert "score" not in rec
    # The oversized area was never handed to the bank.
    assert FRAME_AREA not in bank.areas


def test_empty_mask_yields_no_detection_record():
    _, _, _, _, records = _run()
    rec = records[2]  # row 2, source index 7, empty mask
    assert rec["index"] == 7
    assert rec["area"] == 0
    assert rec["bbox"] is None
    assert rec["track_alive"] is False
    assert "verdict" not in rec


def test_on_frame_called_once_per_propagated_frame():
    frames, _, _, on_frame_calls, records = _run()
    assert len(on_frame_calls) == len(frames)
    # Each callback receives the record and the matching source frame's rgb.
    for (rec, rgb), (_, src_rgb), out_rec in zip(on_frame_calls, frames, records):
        assert rec is out_rec
        assert rgb is src_rgb


def test_records_map_one_to_one_onto_source_indices():
    frames, _, _, _, records = _run()
    assert len(records) == len(frames)
    assert [r["index"] for r in records] == SOURCE_INDICES


def test_generate_lock_path_runs_under_the_lock():
    # A real Lock exercises the `with generate_lock:` branch end-to-end.
    _, _, _, _, records = _run(generate_lock=threading.Lock())
    assert [r["index"] for r in records] == SOURCE_INDICES
