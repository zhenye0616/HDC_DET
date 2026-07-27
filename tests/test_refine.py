"""Unit tests for the tiny-target silhouette refinement (hdc_det.refine).

No torch and no bank: synthetic frames exercise the gate, each guard, and the
success path; a scripted pipeline run checks the SAM-owned bbox contract and
the refined-regime loose floor.
"""
import numpy as np
import pytest

from hdc_det import refine as refine_mod
from hdc_det.refine import (mask_long_side, refine_silhouette,
                            refined_verdict)


def _scene(drone_val=40, sky_val=200, size=(120, 120), tri_at=(50, 50)):
    """Bright-sky RGB frame with a small dark triangle; returns (rgb, blob).

    ``blob`` is a deliberately bloated convex mask around the triangle — the
    shape of SAM's typical tiny-target output.
    """
    rgb = np.full((*size, 3), sky_val, dtype=np.uint8)
    y, x = tri_at
    tri = np.zeros(size, dtype=bool)
    for r in range(7):                        # 7-row delta, widening downward
        tri[y + r, x - r:x + r + 1] = True
    rgb[tri] = drone_val
    blob = np.zeros(size, dtype=bool)
    yy, xx = np.mgrid[:size[0], :size[1]]
    blob[(yy - (y + 3)) ** 2 + (xx - x) ** 2 <= 6 ** 2] = True  # 13px < gate
    return rgb, tri, blob


def test_long_side_and_empty():
    assert mask_long_side(np.zeros((10, 10), dtype=bool)) == 0
    m = np.zeros((10, 10), dtype=bool)
    m[2:5, 1:8] = True
    assert mask_long_side(m) == 7
    out, used, why = refine_silhouette(np.zeros((10, 10, 3), np.uint8),
                                       np.zeros((10, 10), dtype=bool))
    assert not used and why == "empty"


def test_gate_leaves_large_masks_untouched():
    rgb = np.full((120, 120, 3), 200, dtype=np.uint8)
    big = np.zeros((120, 120), dtype=bool)
    big[20:60, 20:60] = True                  # 40px >= 16px gate
    out, used, why = refine_silhouette(rgb, big)
    assert not used and why == "gated_off"
    assert out is big


def test_refines_tiny_dark_target_toward_true_shape():
    rgb, tri, blob = _scene()
    out, used, why = refine_silhouette(rgb, blob)
    assert used and why == "refined"
    # The refined component is scale-free; compare via fill ratio of its bbox:
    # a delta fills ~50% of its bbox, the input blob ~78%.
    ys, xs = np.nonzero(out)
    fill = out.sum() / ((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
    assert fill < 0.65


def test_low_contrast_falls_back():
    rgb, _, blob = _scene(drone_val=190)      # 10 grey levels off the sky
    out, used, why = refine_silhouette(rgb, blob)
    assert not used and why == "low_contrast"
    assert out is blob


def test_disagreeing_component_falls_back():
    rgb, tri, blob = _scene()
    far = np.zeros_like(blob)
    far[100:106, 100:112] = True              # box nowhere near the drone
    out, used, why = refine_silhouette(rgb, far)
    assert not used
    assert out is far


def test_disabled_via_env(monkeypatch):
    monkeypatch.setattr(refine_mod, "REFINE_MAX_PX", 0)
    rgb, _, blob = _scene()
    out, used, why = refine_silhouette(rgb, blob)
    assert not used and why == "disabled"


def test_refined_verdict_floor():
    assert refined_verdict(0.55, "MATCH_LOOSE") == "REJECT"
    assert refined_verdict(0.65, "MATCH_LOOSE") == "MATCH_LOOSE"
    assert refined_verdict(0.75, "MATCH_STRICT") == "MATCH_STRICT"
    assert refined_verdict(0.30, "REJECT") == "REJECT"


# ---- pipeline integration: scripted predictor + bank ----

class _FakePredictor:
    def __init__(self, masks):
        self._masks = masks

    def init_state(self, video_path, offload_video_to_cpu=True):
        return {}

    def add_new_points_or_box(self, state, frame_idx, obj_id, box):
        pass

    def propagate_in_video(self, state):
        for i, m in enumerate(self._masks):
            yield i, [1], [m.astype(np.float32) * 10.0 - 5.0]


class _ScriptedBank:
    """Returns a scripted score; records the mask areas it was queried with."""

    def __init__(self, score):
        self._score = score
        self.query_areas = []

    def query(self, mask):
        self.query_areas.append(int(np.asarray(mask, dtype=bool).sum()))
        s = self._score
        verdict = ("MATCH_STRICT" if s >= 0.70
                   else "MATCH_LOOSE" if s >= 0.50 else "REJECT")
        return s, verdict, (0.0, 0.0, 0.0)


def test_pipeline_refines_tiny_and_keeps_sam_bbox():
    from hdc_det.pipeline import segment_and_match

    rgb, tri, blob = _scene()
    bank = _ScriptedBank(0.55)
    recs = segment_and_match([(0, rgb)], [40, 40, 60, 60], bank,
                             _FakePredictor([blob]))
    assert len(recs) == 1
    rec = recs[0]
    # refined mask (upscaled crop space) reached the bank, not the blob
    assert bank.query_areas[0] != int(blob.sum())
    assert rec.get("refined") is True
    assert rec["match_source"] == "otsu_refined"
    assert rec["match_polygon"]
    assert rec["match_polygon"] != rec["polygon"]
    # 0.55 < REFINE_LOOSE 0.60 -> refined-regime floor demotes to REJECT
    assert rec["verdict"] == "REJECT"
    # bbox stays SAM-owned: matches the blob, not the refined component
    ys, xs = np.nonzero(blob)
    assert rec["bbox"] == [int(xs.min()), int(ys.min()),
                           int(xs.max() - xs.min() + 1),
                           int(ys.max() - ys.min() + 1)]


def test_refined_match_contour_is_serialized_separately_from_sam_polygon():
    """The UI gets HDC's refined contour without replacing SAM tracking."""
    from hdc_det.trackio import serialize_frame

    row = serialize_frame({"index": 3, "bbox": [1, 2, 3, 4], "score": 0.66,
                           "verdict": "MATCH_LOOSE", "pose": [0, -90, 0],
                           "polygon": [[1, 2]], "refined": True})
    assert set(row) == {"index", "segments"}
    assert set(row["segments"][0]) == {"bbox", "score", "verdict", "pose",
                                       "polygon", "match_polygon",
                                       "match_source"}
    assert row["segments"][0]["match_source"] == "otsu_refined"
    assert row["segments"][0]["match_polygon"] == [[1, 2]]


def test_pipeline_leaves_large_targets_unrefined():
    from hdc_det.pipeline import segment_and_match

    rgb = np.full((120, 120, 3), 200, dtype=np.uint8)
    big = np.zeros((120, 120), dtype=bool)
    big[20:60, 20:60] = True
    bank = _ScriptedBank(0.55)
    recs = segment_and_match([(0, rgb)], [20, 20, 60, 60], bank,
                             _FakePredictor([big]))
    rec = recs[0]
    assert "refined" not in rec
    assert rec["match_source"] == "sam_mask"
    assert rec["verdict"] == "MATCH_LOOSE"    # default 0.50 floor untouched
    assert bank.query_areas[0] == int(big.sum())
