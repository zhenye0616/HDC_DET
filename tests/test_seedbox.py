"""Unit tests for the camera-motion-compensated auto-seeder (seedbox.py).

Dependency-free: synthetic frames, no video decode, no torch. The synthetic
scene is a bright square translating over a flat background — the canonical
"independently moving object, static camera" case (LK falls back to the
identity warp on the featureless background, which is the intended path).
"""
import numpy as np

from hdc_det.seedbox import SEED_WINDOW, propose_seed_box

H, W = 80, 96
SQ = 10          # square side, px
STEP = 4         # px moved per sampled row
X0, Y0 = 12, 34  # row-0 position (kept clear of the blanked border)


def _square_frames(n_rows):
    frames = []
    for row in range(n_rows):
        rgb = np.full((H, W, 3), 30, dtype=np.uint8)
        x = X0 + STEP * row
        rgb[Y0:Y0 + SQ, x:x + SQ] = 230
        frames.append((row * 4, rgb))  # non-trivial source indices
    return frames


def test_moving_square_is_proposed_at_its_current_position():
    frames = _square_frames(SEED_WINDOW + 2)
    props = propose_seed_box(frames)
    assert props, "expected at least one proposal for a cleanly moving object"
    top = props[0]
    assert 0 <= top["row"] < SEED_WINDOW
    # the square's centre at the proposed row must sit inside the box
    cx = X0 + STEP * top["row"] + SQ / 2
    cy = Y0 + SQ / 2
    x1, y1, x2, y2 = top["box"]
    assert x1 <= cx <= x2 and y1 <= cy <= y2
    # box must cover the full square (with margin), not a fragment of it
    assert (x2 - x1) >= SQ and (y2 - y1) >= SQ
    assert 0.0 < top["confidence"] <= 0.99


def test_static_scene_yields_no_proposals():
    frames = [(i, np.full((H, W, 3), 30, dtype=np.uint8))
              for i in range(SEED_WINDOW + 2)]
    assert propose_seed_box(frames) == []


def test_too_few_frames_yields_no_proposals():
    assert propose_seed_box(_square_frames(2)) == []
    assert propose_seed_box([]) == []


def test_only_first_scan_rows_are_examined():
    # object appears ONLY after the seed window -> nothing to propose
    frames = []
    for row in range(SEED_WINDOW + 6):
        rgb = np.full((H, W, 3), 30, dtype=np.uint8)
        if row >= SEED_WINDOW + 2:
            x = X0 + STEP * (row - SEED_WINDOW - 2)
            rgb[Y0:Y0 + SQ, x:x + SQ] = 230
        frames.append((row, rgb))
    assert propose_seed_box(frames) == []
