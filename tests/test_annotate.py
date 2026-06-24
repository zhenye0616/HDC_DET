import numpy as np

from annotate import MOTION_COLOR, TRACK_CONFIRMED, render_frame
from detect import COLORS


class ConfirmedTrack:
    id = 3
    state = "confirmed"
    bbox = (12, 12, 10, 8)


class TentativeTrack:
    id = 4
    state = "tentative"
    bbox = (30, 20, 8, 6)


def test_render_frame_draws_only_signal():
    # Signal only: bank matches + confirmed tracks. Motion boxes, SAM REJECTs,
    # and tentative tracks are suppressed so the genuine targets aren't buried.
    frame = np.zeros((40, 50, 3), dtype=np.uint8)
    img = render_frame(
        frame,
        [(1, 2, 10, 8)],                                       # motion: suppressed
        [{"bbox": [5, 6, 10, 8], "verdict": "MATCH_STRICT"},
         {"bbox": [25, 25, 8, 6], "verdict": "REJECT"}],       # reject: suppressed
        [ConfirmedTrack(), TentativeTrack()],                  # tentative: suppressed
        {3: [[13, 13], [18, 15]]},
    )
    assert img.size == (50, 40)
    pix = img.load()
    assert pix[5, 6] == COLORS["MATCH_STRICT"]   # match drawn
    assert pix[12, 12] == TRACK_CONFIRMED        # confirmed track drawn
    assert pix[1, 2] != MOTION_COLOR             # motion box NOT drawn
    assert pix[25, 25] == (0, 0, 0)              # REJECT segment NOT drawn
    assert pix[30, 20] == (0, 0, 0)              # tentative track NOT drawn
