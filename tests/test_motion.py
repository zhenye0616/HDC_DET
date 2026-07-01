import base64

import numpy as np
from motion import MOTION_FIELD_GRID_W, MotionProposer, MotionROITracker


def _decode_field(field):
    w, h = field["w"], field["h"]
    data = np.frombuffer(base64.b64decode(field["data"]), dtype=np.uint8)
    return data.reshape(h, w)


def _frame(square=None):
    f = np.full((200, 320, 3), 120, np.uint8)   # flat gray background
    if square is not None:
        x, y, w, h = square
        f[y:y+h, x:x+w] = 255
    return f


def _textured_frame():
    rng = np.random.default_rng(3)
    g = rng.normal(125, 30, (180, 260, 1)).clip(0, 255).astype(np.uint8)
    f = np.repeat(g, 3, axis=2)
    for y in range(15, 180, 30):
        for x in range(10, 260, 35):
            f[y:y+3, x:x+9] = 220
    return f


def _shift_frame(frame, dx, dy, fill=125):
    h, w = frame.shape[:2]
    out = np.full_like(frame, fill)
    ys0, ys1 = max(0, -dy), min(h, h - dy)
    xs0, xs1 = max(0, -dx), min(w, w - dx)
    out[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx] = frame[ys0:ys1, xs0:xs1]
    return out


def _with_fixed_overlay(frame):
    f = frame.copy()
    f[18:40, 205:250] = 245
    f[24:29, 212:242] = 90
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


def test_motion_roi_tracker_tracks_moving_square_as_stable_roi():
    mt = MotionROITracker(stabilize=False, diff_thresh=20.0, percentile=90.0,
                          min_area=20, promote_hits=2, max_rois=3)
    mt.update(_frame())

    rois = []
    for x in (80, 88, 96, 104):
        rois = mt.update(_frame(square=(x, 70, 28, 24)))

    assert rois
    assert len(mt.tracks) == 1
    assert mt.tracks[0].state == "confirmed"
    rx, ry, rw, rh = rois[0]
    assert rx <= 104 <= rx + rw
    assert ry <= 70 <= ry + rh


def test_motion_field_localizes_energy_on_moving_object():
    mt = MotionROITracker(stabilize=False, diff_thresh=20.0, percentile=90.0,
                          min_area=20)
    mt.update(_frame())
    for x in (80, 88, 96, 104):
        mt.update(_frame(square=(x, 70, 28, 24)))

    field = mt.last["motion_field"]
    assert field["w"] == MOTION_FIELD_GRID_W == 64
    assert field["h"] == round(64 * 200 / 320)
    grid = _decode_field(field)
    assert grid.shape == (field["h"], field["w"])
    assert grid.dtype == np.uint8

    gx = int(96 / 320 * field["w"])
    gy = int(70 / 200 * field["h"])
    hot = grid[max(0, gy - 2):gy + 6, max(0, gx - 2):gx + 8]
    assert hot.max() > 100
    # A static corner far from the object stays cold.
    assert grid[-4:, -4:].max() < 40


def test_motion_field_is_cold_for_static_scene():
    mt = MotionROITracker(stabilize=False)
    base = _frame()
    mt.update(base)          # seed frame has no field yet
    assert "motion_field" not in mt.last
    mt.update(base)
    grid = _decode_field(mt.last["motion_field"])
    assert grid.max() < 30


def test_motion_roi_tracker_static_scene_has_no_rois_after_seed():
    mt = MotionROITracker(stabilize=False)
    base = _frame()
    assert mt.update(base) == []
    assert mt.update(base) == []
    assert mt.last["tracks"] == []


def test_motion_roi_tracker_suppresses_camera_translation():
    base = _textured_frame()
    mt = MotionROITracker(stabilize=True, diff_thresh=18.0, percentile=98.5,
                          min_area=8, prompt_min_hits=2, max_rois=4)
    assert mt.update(base) == []

    saw_stabilized = False
    for i in range(1, 5):
        rois = mt.update(_shift_frame(base, dx=i * 4, dy=i * 2))
        saw_stabilized = saw_stabilized or mt.last["stabilized"]
        assert rois == []

    assert saw_stabilized
    assert mt.last["tracks"] == []


def test_motion_roi_tracker_detects_independent_motion_during_camera_translation():
    base = _textured_frame()
    mt = MotionROITracker(stabilize=True, diff_thresh=18.0, percentile=98.0,
                          min_area=10, prompt_min_hits=2, max_rois=4)
    assert mt.update(base) == []

    rois = []
    for i in range(1, 5):
        frame = _shift_frame(base, dx=i * 3, dy=i)
        x, y, w, h = 70 + i * 12, 75 + i * 2, 22, 18
        frame[y:y+h, x:x+w] = 245
        rois = mt.update(frame)

    assert rois
    rx, ry, rw, rh = rois[0]
    assert rx <= x <= rx + rw
    assert ry <= y <= ry + rh


def test_motion_roi_tracker_ignores_fixed_screen_overlay_during_camera_translation():
    base = _textured_frame()
    mt = MotionROITracker(stabilize=True, diff_thresh=18.0, percentile=98.0,
                          min_area=8, prompt_min_hits=2, max_rois=4)
    assert mt.update(_with_fixed_overlay(base)) == []

    for i in range(1, 5):
        rois = mt.update(_with_fixed_overlay(_shift_frame(base, i * 4, i * 2)))
        assert mt.last["stabilized"]
        assert rois == []

    assert mt.last["boxes"] == []
    assert mt.last["tracks"] == []
