import json
import os

import numpy as np
import pytest
from PIL import Image
from hdc_det.make_demo_scenes import (sky_clear, sky_overcast, apply_fog,
                              load_manifest, composite_drone, draw_birds,
                              band, bbox_iou, write_scenes_json, SCENES)

needs_render_manifest = pytest.mark.skipif(
    not os.path.exists("data/renders/manifest.csv"),
    reason="render manifest is absent on this checkout")


def test_sky_clear_shape_dtype_deterministic():
    a = sky_clear(320, 180, np.random.default_rng(1))
    b = sky_clear(320, 180, np.random.default_rng(1))
    assert a.shape == (180, 320, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b)
    # blue-ish: blue channel dominates on average
    assert a[..., 2].mean() > a[..., 0].mean()


def test_sky_overcast_is_gray_and_smooth():
    a = sky_overcast(320, 180, np.random.default_rng(2))
    assert a.shape == (180, 320, 3) and a.dtype == np.uint8
    # near-achromatic: channel means within 12 of each other
    means = a.reshape(-1, 3).mean(0)
    assert means.max() - means.min() < 12


def test_apply_fog_pulls_toward_gray():
    dark = np.zeros((64, 64, 3), np.uint8)
    fogged = apply_fog(dark, 0.6)
    assert fogged.mean() > 100          # blacks lifted
    full = apply_fog(dark, 1.0)
    assert abs(float(full.mean()) - 207) < 6   # ~fog color


@needs_render_manifest
def test_load_manifest_keys_are_int_pose_tuples():
    m = load_manifest("data/renders")
    assert len(m) == 3744
    assert m[(0, -90, 0)] == "y000_p-090_r000.png"


def test_composite_drone_pastes_at_requested_width():
    bg = Image.fromarray(sky_overcast(640, 360, np.random.default_rng(0)))
    before = np.asarray(bg).copy()
    rgba = np.zeros((20, 40, 4), dtype=np.uint8)
    rgba[2:18, 3:37, :3] = (90, 100, 110)
    rgba[2:18, 3:37, 3] = 255
    render = Image.fromarray(rgba, "RGBA")
    bbox = composite_drone(bg, render, center=(320, 180), width_px=80)
    x, y, w, h = bbox
    assert abs(w - 80) <= 2
    assert 0 <= x and x + w <= 640 and 0 <= y and y + h <= 360
    after = np.asarray(bg)
    assert (before != after).any()           # pixels changed
    assert (before[y:y + h, x:x + w] != after[y:y + h, x:x + w]).any()


def test_draw_birds_marks_pixels_and_returns_boxes():
    bg = Image.fromarray(sky_overcast(640, 360, np.random.default_rng(0)))
    before = np.asarray(bg).copy()
    boxes = draw_birds(bg, np.random.default_rng(3), n=4,
                       region=(50, 50, 590, 200))
    assert len(boxes) == 4
    assert (np.asarray(bg) != before).any()
    for x, y, w, h in boxes:
        assert 0 <= x and 0 <= y and w > 0 and h > 0


def test_build_scene_returns_three_tuple_birds_only():
    from hdc_det.make_demo_scenes import build_scene
    spec = {"name": "t", "sky": "clear", "fog": 0.0, "birds": 2, "drones": []}
    img, drone_bboxes, bird_bboxes = build_scene(
        spec, {}, np.random.default_rng(11))
    assert drone_bboxes == []
    assert len(bird_bboxes) == 2
    assert all(len(b) == 4 for b in bird_bboxes)


def test_build_scene_returns_drone_and_bird_bboxes(tmp_path):
    from hdc_det.make_demo_scenes import build_scene
    rgba = np.zeros((20, 40, 4), dtype=np.uint8)
    rgba[2:18, 3:37, :3] = (90, 100, 110)
    rgba[2:18, 3:37, 3] = 255
    Image.fromarray(rgba, "RGBA").save(tmp_path / "fixture.png")
    spec = {
        "name": "fixture",
        "sky": "clear",
        "fog": 0.0,
        "birds": 4,
        "drones": [{
            "pose": (0, 0, 0),
            "width": 80,
            "center": (950, 300),
            "expect": "strict",
        }],
    }
    img, drone_bboxes, bird_bboxes = build_scene(
        spec,
        {(0, 0, 0): "fixture.png"},
        np.random.default_rng(11),
        renders_dir=str(tmp_path),
    )
    assert len(drone_bboxes) == len(spec["drones"])
    assert len(bird_bboxes) == spec["birds"]
    assert all(len(b) == 4 for b in bird_bboxes)


def test_band_thresholds():
    assert band(0.80, 0.78, 0.48) == "strict"
    assert band(0.78, 0.78, 0.48) == "strict"     # inclusive, matches hdc.py
    assert band(0.60, 0.78, 0.48) == "loose"
    assert band(0.48, 0.78, 0.48) == "loose"
    assert band(0.30, 0.78, 0.48) == "reject"


def test_bbox_iou():
    assert bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert bbox_iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert abs(bbox_iou((0, 0, 10, 10), (5, 0, 10, 10)) - 1 / 3) < 1e-9


def test_scene_roster_sane():
    names = [s["name"] for s in SCENES]
    assert len(names) == len(set(names)) == 8
    for s in SCENES:
        assert s["sky"] in ("clear", "overcast")
        assert 0.0 <= s["fog"] <= 1.0
        for d in s["drones"]:
            assert d["expect"] in ("strict", "loose", "loose+")
            assert len(d["pose"]) == 3
        sl = s["sliders"]
        assert set(sl) == {"pred_iou", "stability", "strict", "loose"}


def _rec(name, score):
    return dict(name=name, file=name + ".png", caption="c", sliders={},
                expects=[], verified_scores=[score])


def test_write_scenes_json_only_merge_keeps_others_drops_stale(tmp_path):
    out = str(tmp_path)
    a, b = SCENES[0]["name"], SCENES[1]["name"]
    write_scenes_json(out, [_rec(a, 0.9), _rec(b, 0.8)])
    path = tmp_path / "scenes.json"
    # inject a stale entry for a scene no longer in the roster
    data = json.loads(path.read_text())
    data.append(_rec("renamed_away", 0.5))
    path.write_text(json.dumps(data))

    # --only rerun of scene b: a survives, b updated, stale entry dropped
    write_scenes_json(out, [_rec(b, 0.7)], only=b)
    data = json.loads(path.read_text())
    assert [r["name"] for r in data] == [a, b]
    assert data[1]["verified_scores"] == [0.7]
