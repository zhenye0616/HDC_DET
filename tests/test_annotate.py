import numpy as np

from annotate import MOTION_COLOR, TRACK_TENTATIVE, render_frame
from detect import COLORS


class Track:
    id = 3
    state = "tentative"
    bbox = (12, 12, 10, 8)


def test_render_frame_draws_expected_overlays():
    frame = np.zeros((40, 50, 3), dtype=np.uint8)
    img = render_frame(
        frame,
        [(1, 2, 10, 8)],
        [{"bbox": [5, 6, 10, 8], "verdict": "MATCH_STRICT"}],
        [Track()],
        {3: [[13, 13], [18, 15]]},
    )
    assert img.size == (50, 40)
    pix = img.load()
    assert pix[1, 2] == MOTION_COLOR
    assert pix[5, 6] == COLORS["MATCH_STRICT"]
    assert pix[12, 12] == TRACK_TENTATIVE
