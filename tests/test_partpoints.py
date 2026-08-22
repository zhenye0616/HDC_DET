import json

import numpy as np
import pytest

from hdc_det.hdc import CANON, normalize_mask
from hdc_det import partpoints


def bar_mask(h=120, w=200):
    """A hull with a one-sided protrusion: rotationally UNambiguous."""
    m = np.zeros((h, w), bool)
    m[40:80, 20:120] = True          # body
    m[56:64, 120:190] = True         # barrel, one end only
    return m


def square_mask(h=120, w=200):
    """A square: identical under 90 degree rotation, so fully ambiguous."""
    m = np.zeros((h, w), bool)
    m[30:90, 60:120] = True
    return m


def annotation(points, key="y000_p+000_r000.png"):
    return {
        "schema_version": partpoints.SCHEMA_VERSION,
        "canon": CANON,
        "point_part": {"barrel_tip": "BARREL", "barrel_base": "BARREL",
                       "wheelA1": "WHEELS"},
        "poses": {key: points},
    }


class TestGeometry:
    def test_matches_normalize_mask_extent(self):
        g = partpoints.canon_geometry(bar_mask())
        # normalize_mask scales the long side to exactly CANON.
        assert max(g["nw"], g["nh"]) == CANON

    def test_roundtrip_is_identity(self):
        g = partpoints.canon_geometry(bar_mask())
        for pt in [(25.0, 45.0), (185.0, 60.0), (100.0, 70.0)]:
            back = partpoints.from_canonical(partpoints.to_canonical(pt, g), g)
            assert back[0] == pytest.approx(pt[0], abs=1e-6)
            assert back[1] == pytest.approx(pt[1], abs=1e-6)

    def test_empty_mask_has_no_geometry(self):
        assert partpoints.canon_geometry(np.zeros((10, 10), bool)) is None

    def test_canonical_image_agrees_with_normalize_mask(self):
        mask = bar_mask()
        g = partpoints.canon_geometry(mask)
        mine = np.asarray(partpoints.canonical_image(mask, g),
                          dtype=np.float32).ravel() > 127
        theirs = normalize_mask(mask) > 0
        assert np.array_equal(mine, theirs)


class TestSelfSimilarity:
    def test_symmetric_shape_scores_high(self):
        assert partpoints.self_similarity(square_mask()) > 0.8

    def test_protrusion_lowers_ambiguity(self):
        assert (partpoints.self_similarity(bar_mask())
                < partpoints.self_similarity(square_mask()))

    def test_empty_mask_is_zero(self):
        assert partpoints.self_similarity(np.zeros((8, 8), bool)) == 0.0

    def test_bounded(self):
        for m in (bar_mask(), square_mask()):
            assert 0.0 <= partpoints.self_similarity(m) <= 1.0


class TestAmbiguityGate:
    @pytest.mark.parametrize("value", ("-0.01", "1.01", "nan", "inf",
                                        "not-a-number"))
    def test_invalid_environment_gate_falls_back_to_default(self, monkeypatch,
                                                             value):
        monkeypatch.setenv("HDC_PART_GATE", value)
        assert partpoints._env_gate() == 0.60

    @pytest.mark.parametrize("gate", (0.0, 1.0))
    def test_valid_boundary_gates_are_preserved(self, gate):
        assert partpoints._gate_value(gate) == gate

    @pytest.mark.parametrize("gate", (-0.01, 1.01, float("nan"),
                                       float("inf"), "not-a-number"))
    def test_invalid_explicit_gate_raises_and_safe_placement_withholds(self,
                                                                         gate):
        ann = annotation({"barrel_tip": [60.0, 32.0, 1]})
        selection = partpoints._selection(
            (0, 0, 0), "best_first_hand", "known", 1, 0.8, 0.1, 3
        )
        with pytest.raises(ValueError, match=r"within \[0, 1\]"):
            partpoints.place_explanation(
                bar_mask(), selection, ann, gate=gate
            )
        withheld = partpoints.place_explanation_safe(
            bar_mask(), selection, ann, gate=gate
        )
        assert withheld["status"] == "invalid_gate"
        assert withheld["points"] == []
        assert withheld["threshold"] == partpoints.DEFAULT_GATE


class TestPoseKey:
    @pytest.mark.parametrize("pose,expected", [
        ((0, 0, 0), "y000_p+000_r000.png"),
        ((0, -90, 0), "y000_p-090_r000.png"),
        ((315.0, 75.0, 240.0), "y315_p+075_r240.png"),
        ((105.4, 29.6, 179.5), "y105_p+030_r180.png"),
    ])
    def test_formats_like_the_sweep(self, pose, expected):
        assert partpoints.pose_key(pose) == expected


class TestPlaceExplanation:
    @staticmethod
    def selection(pose=(0, 0, 0)):
        return partpoints._selection(
            pose, "best_first_hand", "known", 1, 0.8, 0.1, 3
        )

    def test_places_only_visible_barrel_tip_in_frame_space(self):
        mask = bar_mask()
        ann = annotation({"barrel_tip": [60.0, 32.0, 1],
                          "barrel_base": [30.0, 32.0, 1],
                          "wheelA1": [20.0, 40.0, 1]})
        out = partpoints.place_explanation(mask, self.selection(), ann)
        assert out["status"] == "placed" and not out["blocked"]
        assert [p["name"] for p in out["points"]] == ["barrel_tip"]
        ys, xs = np.nonzero(mask)
        for p in out["points"]:
            assert xs.min() - 2 <= p["x"] <= xs.max() + 2
            assert ys.min() - 2 <= p["y"] <= ys.max() + 2

    def test_invisible_barrel_tip_is_explicitly_withheld(self):
        ann = annotation({"barrel_tip": [60.0, 32.0, 0],
                          "barrel_base": [30.0, 32.0, 1],
                          "wheelA1": [20.0, 40.0, 1]})
        out = partpoints.place_explanation(
            bar_mask(), self.selection(), ann
        )
        assert out["status"] == "missing_barrel_tip"
        assert out["points"] == []

    def test_ambiguous_outline_is_blocked_and_draws_nothing(self):
        ann = annotation({"barrel_tip": [32.0, 32.0, 1],
                          "barrel_base": [20.0, 32.0, 1],
                          "wheelA1": [20.0, 40.0, 1]})
        out = partpoints.place_explanation(
            square_mask(), self.selection(), ann
        )
        assert out["status"] == "orientation_ambiguous"
        assert out["blocked"] is True
        assert out["points"] == []
        assert out["gate"] >= out["threshold"]

    def test_unknown_pose_has_an_explicit_status(self):
        ann = annotation({"barrel_tip": [60.0, 32.0, 1],
                          "barrel_base": [30.0, 32.0, 1],
                          "wheelA1": [20.0, 40.0, 1]})
        out = partpoints.place_explanation(
            bar_mask(), self.selection((15, 15, 30)), ann
        )
        assert out["status"] == "missing_pose_key"
        assert out["points"] == []

    def test_empty_mask_is_failure_contained(self):
        ann = annotation({"barrel_tip": [60.0, 32.0, 1],
                          "barrel_base": [30.0, 32.0, 1],
                          "wheelA1": [20.0, 40.0, 1]})
        out = partpoints.place_explanation_safe(
            np.zeros((10, 10), bool), self.selection(), ann
        )
        assert out["status"] == "internal_error"
        assert out["points"] == []

    def test_missing_annotation_has_an_explicit_status(self):
        out = partpoints.place_explanation(
            bar_mask(), self.selection(), None
        )
        assert out["status"] == "annotation_missing"
        assert out["points"] == []

    def test_malformed_barrel_row_is_explicitly_withheld(self):
        ann = annotation({"barrel_tip": "not-a-row"})
        out = partpoints.place_explanation_safe(
            bar_mask(), self.selection(), ann
        )
        assert out["status"] == "missing_barrel_tip"
        assert out["points"] == []

    def test_public_contract_is_demo_only_and_unqualified(self):
        ann = annotation({"barrel_tip": [60.0, 32.0, 1]})
        out = partpoints.place_explanation(
            bar_mask(), self.selection(), ann
        )
        assert out["status"] == "placed"
        assert out["point_set"] == "barrel_tip"
        assert out["experimental"] is False
        assert out["qualified"] is False
        assert out["accuracy_qualified"] is False
        assert out["decision_role"] == "display_only"
        assert len(out["points"]) == 1

    def test_removed_runtime_expansion_and_legacy_placement_surfaces(self):
        for name in ("part_point_set", "annotation_point_names", "place",
                     "place_safe", "PART_STRICT_POSE"):
            assert not hasattr(partpoints, name)


class TestAnnotationLoading:
    def test_rejects_wrong_schema_version(self, tmp_path):
        p = tmp_path / "a.points.json"
        p.write_text(json.dumps({"schema_version": 999, "canon": CANON,
                                 "poses": {}}))
        assert partpoints.load_annotation(str(p)) is None

    def test_rejects_mismatched_canon(self, tmp_path):
        p = tmp_path / "b.points.json"
        p.write_text(json.dumps({"schema_version": partpoints.SCHEMA_VERSION,
                                 "canon": CANON + 1, "poses": {}}))
        assert partpoints.load_annotation(str(p)) is None

    def test_missing_file_is_none_not_an_error(self, tmp_path):
        assert partpoints.load_annotation(str(tmp_path / "nope.json")) is None

    def test_loads_a_valid_sidecar(self, tmp_path):
        p = tmp_path / "c.points.json"
        p.write_text(json.dumps(annotation({"barrel_tip": [1.0, 2.0, 1]})))
        assert partpoints.load_annotation(str(p))["canon"] == CANON

    def test_path_for_bank(self):
        got = partpoints.annotation_path_for_bank("/x/data/banks/t72_v1.npz")
        assert got.endswith(
            "/data/annotations/t72_v1.points.json".replace("/", __import__(
                "os").sep))

    def test_path_for_bank_at_data_root(self):
        got = partpoints.annotation_path_for_bank("/x/data/bank.npz")
        assert got.endswith(
            "/data/annotations/bank.points.json".replace("/", __import__(
                "os").sep))

    def test_t72_sidecar_bytes_are_pinned(self, tmp_path):
        payload = annotation({"barrel_tip": [1.0, 2.0, 1]})
        payload["mesh_id"] = partpoints.FIRST_HAND_MESH_ID
        payload["render_manifest_sha256"] = (
            partpoints.FIRST_HAND_RENDER_MANIFEST_SHA256
        )
        p = tmp_path / "tampered.points.json"
        p.write_text(json.dumps(payload))
        partpoints._CACHE.clear()
        assert partpoints.load_annotation(str(p)) is None


class TestShippedSidecar:
    """The real artifact must satisfy the runtime contract."""

    def test_loads_and_places_on_a_real_pose(self):
        import os
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "data/annotations/t72_v1.points.json")
        if not os.path.exists(path):
            pytest.skip("shipped sidecar not present")
        ann = partpoints.load_annotation(path)
        assert ann is not None
        assert ann["point_names"] == ["barrel_tip"]
        assert ann["point_part"] == {"barrel_tip": "BARREL"}
        assert len(ann["poses"]) == 3744
        assert all(set(rows) == {"barrel_tip"}
                   for rows in ann["poses"].values())
        # every baked coordinate lies inside the canonical frame
        rows = ann["poses"]["y000_p-090_r000.png"]
        for name, (cx, cy, _vis) in rows.items():
            assert -2 <= cx <= CANON + 2, name
            assert -2 <= cy <= CANON + 2, name


class TestKillSwitch:
    def test_disabled_env_stops_the_sidecar_loading(self, tmp_path, monkeypatch):
        p = tmp_path / "k.points.json"
        p.write_text(json.dumps(annotation({"barrel_tip": [1.0, 2.0, 1]})))
        partpoints._CACHE.clear()
        monkeypatch.setattr(partpoints, "ENABLED", False)
        assert partpoints.load_annotation(str(p)) is None
        partpoints._CACHE.clear()
        monkeypatch.setattr(partpoints, "ENABLED", True)
        assert partpoints.load_annotation(str(p)) is not None
        partpoints._CACHE.clear()
