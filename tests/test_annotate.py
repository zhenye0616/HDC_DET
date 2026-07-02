import numpy as np

from annotate import COLORS, MOTION_COLOR, render_frame


class ConfirmedTrack:
    id = 3
    state = "confirmed"
    bbox = (12, 12, 10, 8)
    verdict_best = "MATCH_STRICT"


class TentativeTrack:
    id = 4
    state = "tentative"
    bbox = (30, 20, 8, 6)
    verdict_best = "MATCH_STRICT"


class RejectedTrack:
    id = 5
    state = "confirmed"
    bbox = (38, 28, 8, 6)
    verdict_best = "REJECT"


class StaleTrack:
    id = 6
    state = "confirmed"
    bbox = (22, 30, 8, 6)
    verdict_best = "MATCH_STRICT"
    pos_fresh = False          # coasting without recent SAM support


def test_render_frame_draws_only_signal():
    # Operator view highlights HDC non-reject candidates. Motion boxes, SAM
    # proposal boxes, and rejected tracks are suppressed.
    frame = np.zeros((40, 50, 3), dtype=np.uint8)
    img = render_frame(
        frame,
        [(1, 2, 10, 8)],                                       # motion: suppressed
        [{"bbox": [5, 6, 10, 8], "verdict": "MATCH_STRICT"}],  # proposal: suppressed
        [ConfirmedTrack(), TentativeTrack(), RejectedTrack(), StaleTrack()],
        {3: [[13, 13], [18, 15]]},
    )
    assert img.size == (50, 40)
    pix = img.load()
    assert pix[12, 12] == COLORS["MATCH_STRICT"] # confirmed match drawn
    assert pix[1, 2] != MOTION_COLOR             # motion box NOT drawn
    assert pix[5, 6] == (0, 0, 0)                # proposal segment NOT drawn
    assert pix[30, 20] == COLORS["MATCH_STRICT"] # tentative match drawn
    assert pix[38, 28] == (0, 0, 0)              # rejected track NOT drawn
    assert pix[22, 30] == (0, 0, 0)              # stale coasted box NOT drawn
