import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from motion import MotionProposer


def _frame(square=None):
    f = np.full((200, 320, 3), 120, np.uint8)   # flat gray background
    if square is not None:
        x, y, w, h = square
        f[y:y+h, x:x+w] = 255
    return f


def test_static_scene_proposes_nothing_after_warmup():
    mp = MotionProposer(alpha=0.5)
    base = _frame()
    for _ in range(5):
        mp.update(base)
    assert mp.update(base) == []


def test_moving_square_is_proposed():
    mp = MotionProposer(alpha=0.2, thresh=25.0)
    mp.update(_frame())                          # seed background
    boxes = mp.update(_frame(square=(100, 80, 40, 40)))
    assert any(abs(x - 100) < 15 and abs(y - 80) < 15 for x, y, w, h in boxes)
