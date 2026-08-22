import numpy as np
from PIL import Image

from hdc_det.framesource import (frames_from_dir, natural_key, resized_shape,
                         sampled_indices, uniform_size_frames)


def test_natural_sort_key_orders_numbered_names():
    names = ["frame10.png", "frame2.png", "frame01.png"]
    assert sorted(names, key=natural_key) == ["frame01.png", "frame2.png", "frame10.png"]


def test_sampled_indices_honors_fps_window_and_cap():
    assert sampled_indices(100, 10, fps=2, start=1, end=3,
                           max_frames=3) == [10, 15, 20]


def test_resized_shape_scales_long_side_only_when_needed():
    assert resized_shape(500, 1000, 1024) == (500, 1000)
    assert resized_shape(1000, 2000, 1000) == (500, 1000)


def test_uniform_size_frames_resizes_to_first_processed_frame():
    warnings = []
    frames = [
        (0, np.zeros((20, 40, 3), dtype=np.uint8)),
        (1, np.zeros((30, 30, 3), dtype=np.uint8)),
    ]
    out = list(uniform_size_frames(frames, max_long_side=20,
                                   warn=warnings.append))
    assert out[0][1].shape[:2] == (10, 20)
    assert out[1][1].shape[:2] == (10, 20)
    assert warnings and "resizing" in warnings[0]


def test_frames_from_dir_natural_sort_and_skip_bad_image(tmp_path):
    Image.fromarray(np.full((4, 5, 3), 20, dtype=np.uint8)).save(tmp_path / "f10.png")
    Image.fromarray(np.full((4, 5, 3), 10, dtype=np.uint8)).save(tmp_path / "f2.png")
    (tmp_path / "bad.png").write_text("not an image")
    (tmp_path / "notes.txt").write_text("ignore")

    frames = list(frames_from_dir(str(tmp_path), max_long_side=1024))
    assert [int(f[0, 0, 0]) for _idx, f in frames] == [10, 20]


def test_frames_from_dir_applies_indices_before_decode(tmp_path, monkeypatch):
    for index in range(4):
        Image.fromarray(
            np.full((4, 5, 3), index, dtype=np.uint8)
        ).save(tmp_path / f"f{index}.png")
    original_open = Image.open
    opened = []

    def recording_open(path, *args, **kwargs):
        opened.append(str(path))
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Image, "open", recording_open)
    frames = list(
        frames_from_dir(
            str(tmp_path), max_long_side=1024, indices={1, 3}
        )
    )

    assert [index for index, _frame in frames] == [1, 3]
    assert [path.rsplit("/", 1)[-1] for path in opened] == ["f1.png", "f3.png"]
