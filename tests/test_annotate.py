import numpy as np
from PIL import Image

from hdc_det.annotate import COLORS, render_frame


def test_render_frame_draws_matched_record():
    frame = np.zeros((40, 50, 3), dtype=np.uint8)
    record = {
        "index": 0,
        "bbox": [12, 12, 10, 8],
        "area": 80,
        "score": 0.81,
        "verdict": "MATCH_STRICT",
        "pose": [0, -90, 30],
        "polygon": [[12, 12], [22, 12], [22, 20], [12, 20]],
    }
    img = render_frame(frame, record)
    assert isinstance(img, Image.Image)
    assert img.size == (50, 40)
    pix = img.load()
    assert pix[12, 12] == COLORS["MATCH_STRICT"]


def test_render_frame_no_mask_record_returns_bare_frame():
    frame = np.zeros((40, 50, 3), dtype=np.uint8)
    img = render_frame(frame, {"index": 1, "bbox": None, "area": 0})
    assert isinstance(img, Image.Image)
    assert img.size == (50, 40)
    pix = img.load()
    # Nothing drawn: the frame is left untouched.
    assert pix[12, 12] == (0, 0, 0)


def test_render_frame_confirmed_track_stays_confirmed_on_low_recheck():
    frame = np.zeros((40, 50, 3), dtype=np.uint8)
    record = {
        "index": 0,
        "bbox": [12, 12, 10, 8],
        "score": 0.41,
        "verdict": "REJECT",
        "polygon": [[12, 12], [22, 12], [22, 20], [12, 20]],
        "track_confirmed": True,
    }
    img = render_frame(frame, record)
    assert img.load()[12, 12] == COLORS["TRACK_CONFIRMED"]
