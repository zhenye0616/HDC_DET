import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from detector import flying_detections, box_silhouette, bank_type, FLYING_CLASSES


def test_flying_detections_filters_class_and_conf():
    rows = [
        ("airplane", 0.80, (10, 10, 30, 25)),   # keep
        ("bird",     0.50, (40, 40, 60, 55)),    # keep
        ("boat",     0.90, (0, 0, 5, 5)),        # drop: not flying
        ("kite",     0.05, (1, 1, 9, 9)),        # drop: below conf
        ("airplane", 0.30, (5, 5, 5, 5)),        # drop: degenerate box
    ]
    out = flying_detections(rows, conf_thr=0.15)
    assert [d["cls"] for d in out] == ["airplane", "bird"]
    assert out[0]["bbox"] == [10, 10, 20, 15]      # x,y,w,h
    assert out[0]["score"] == 0.80
    assert all(c in FLYING_CLASSES for c in (d["cls"] for d in out))


def test_box_silhouette_extracts_dark_foreground():
    # bright sky with a dark drone blob inside the box
    frame = np.full((40, 50, 3), 200, dtype=np.uint8)
    frame[18:22, 20:26] = 20                       # dark drone
    mask = box_silhouette(frame, [18, 16, 12, 10])
    assert mask is not None and mask.shape == (40, 50)
    assert mask[19, 22]                            # dark pixel -> foreground
    assert not mask[0, 0]                          # outside box untouched
    assert mask.sum() < 12 * 10                    # not the whole box


def test_box_silhouette_none_on_empty_box():
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    assert box_silhouette(frame, [5, 5, 0, 0]) is None


def test_clean_silhouette_keeps_only_largest_component():
    import pytest
    pytest.importorskip("cv2")
    from detector import _clean_silhouette
    frame = np.full((80, 80, 3), 210, dtype=np.uint8)
    frame[34:46, 32:44] = 15        # main drone blob (dark) inside the box
    frame[28:30, 47:49] = 15        # small disconnected speck inside the crop
    mask = _clean_silhouette(frame, [30, 30, 18, 20], pad=3)
    assert mask is not None
    assert mask[40, 38]             # main blob -> foreground
    assert not mask[28, 47]         # disconnected speck dropped (not largest CC)
    assert mask.sum() < 18 * 20     # not the whole box


def test_box_silhouette_falls_back_when_clean_degenerate():
    # a uniform crop yields no usable clean mask; box_silhouette still returns
    # the cheap fallback rather than None when there IS dark structure.
    frame = np.full((40, 50, 3), 200, dtype=np.uint8)
    frame[18:22, 20:26] = 20
    assert box_silhouette(frame, [18, 16, 12, 10]) is not None
