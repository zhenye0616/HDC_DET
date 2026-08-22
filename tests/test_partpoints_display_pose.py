"""Qualified, display-only T-72 pose selection and placement reasons."""
import gc
import weakref

import numpy as np
import pytest

from hdc_det import partpoints
from hdc_det.hdc import CANON


MESH = "t72_sketchfab_glb_a"
POSES = np.asarray([(0.0, 0.0, 0.0), (30.0, 0.0, 0.0),
                    (60.0, 0.0, 0.0)], dtype=np.float32)


def bar_mask(h=120, w=200):
    mask = np.zeros((h, w), dtype=bool)
    mask[40:80, 20:120] = True
    mask[56:64, 120:190] = True
    return mask


def square_mask(h=120, w=200):
    mask = np.zeros((h, w), dtype=bool)
    mask[30:90, 60:120] = True
    return mask


def annotation(*poses):
    keys = poses or (POSES[0], POSES[1], POSES[2])
    return {
        "schema_version": partpoints.SCHEMA_VERSION,
        "canon": CANON,
        "mesh_id": MESH,
        "render_manifest_sha256": partpoints.FIRST_HAND_RENDER_MANIFEST_SHA256,
        "_source_sha256": partpoints.FIRST_HAND_SIDECAR_SHA256,
        "point_part": {"barrel_tip": "BARREL", "barrel_mid": "BARREL",
                       "barrel_base": "BARREL"},
        "poses": {
            partpoints.pose_key(pose): {
                "barrel_tip": [60.0, 32.0, 1],
                "barrel_mid": [45.0, 32.0, 1],
                "barrel_base": [30.0, 32.0, 1],
            }
            for pose in keys
        },
    }


def known_metadata(*, families=("real", "render", "render"),
                   confidences=("estimated", "known", "known"),
                   meshes=(MESH, MESH, MESH),
                   groups=("real:event", f"render:{MESH}", f"render:{MESH}"),
                   ids=("real:event:0", f"render:{MESH}:1", f"render:{MESH}:2"),
                   aliases=(1, 3, 5), **extra):
    data = {
        "family": np.asarray(families),
        "pose_confidence": np.asarray(confidences),
        "mesh_id": np.asarray(meshes),
        "source_group": np.asarray(groups),
        "memory_id": np.asarray(ids),
        "alias_count": np.asarray(aliases),
    }
    data.update(extra)
    return data


class Bank:
    def __init__(self, scores=(0.99, 0.75, 0.75), metadata=None):
        self.poses = POSES.copy()
        self.metadata = known_metadata() if metadata is None else metadata
        self.scores = np.asarray(scores, dtype=float)
        self.calls = 0

    def score_vector(self, mask):
        self.calls += 1
        return self.scores


def selection(pose=POSES[0]):
    return partpoints._selection(pose, "best_first_hand", "known", 1,
                                 0.8, 0.1, 3)


def test_first_hand_identity_is_reused_without_a_second_score_pass():
    bank = Bank()
    out = partpoints.select_display_pose(
        bank, bar_mask(), POSES[1], 1, annotation(), identity_score=0.88)
    assert bank.calls == 0
    assert out == {
        "pose": [30.0, 0.0, 0.0],
        "source": "identity_first_hand",
        "pose_confidence": "known",
        "memory_index": 1,
        "score": 0.88,
        "margin": None,
        "alias_count": 3,
    }


def test_estimated_identity_uses_lowest_index_tie_among_first_hand_rows():
    bank = Bank(scores=(0.99, 0.75, 0.75))
    out = partpoints.select_display_pose(
        bank, bar_mask(), POSES[0], 0, annotation(), identity_score=0.99)
    assert bank.calls == 1
    assert out["source"] == "best_first_hand"
    assert out["pose"] == [30.0, 0.0, 0.0]
    assert out["memory_index"] == 1
    assert out["score"] == pytest.approx(0.75)
    assert out["margin"] == pytest.approx(0.0)
    assert out["alias_count"] == 3


def test_exact_sidecar_pose_key_and_not_class_or_variant_controls_predicate():
    meta = known_metadata(class_id=np.asarray(["wrong"] * 3),
                          variant=np.asarray(["wrong"] * 3))
    bank = Bank(scores=(0.99, 0.6, 0.9), metadata=meta)
    # Row two looks more similar, but the locked sidecar has no exact pose for
    # it; its bad class/variant labels must be irrelevant either way.
    out = partpoints.select_display_pose(
        bank, bar_mask(), POSES[0], 0, annotation(POSES[0], POSES[1]))
    assert out["source"] == "best_first_hand"
    assert out["memory_index"] == 1
    assert out["pose"] == [30.0, 0.0, 0.0]


@pytest.mark.parametrize("field,value", [
    ("render_manifest_sha256", "0" * 64),
    ("_source_sha256", "0" * 64),
])
def test_first_hand_selection_rejects_unpinned_sidecar_provenance(field, value):
    ann = annotation()
    ann[field] = value
    out = partpoints.select_display_pose(
        Bank(), bar_mask(), POSES[0], 0, ann)
    assert out["source"] == "none"
    assert out["pose"] is None


@pytest.mark.parametrize("field,bad", [
    ("family", "real"),
    ("pose_confidence", "estimated"),
    ("mesh_id", "other_mesh"),
    ("source_group", "render:other_mesh"),
    ("memory_id", "real:event:1"),
])
def test_each_first_hand_provenance_field_is_required(field, bad):
    meta = known_metadata()
    values = meta[field].copy()
    values[1] = bad
    meta[field] = values
    bank = Bank(metadata=meta)
    out = partpoints.select_display_pose(bank, bar_mask(), POSES[0], 0,
                                         annotation(POSES[1]))
    assert out["source"] == "none"
    assert out["pose"] is None


def test_metadata_free_bank_fails_closed():
    bank = Bank(metadata={})
    out = partpoints.select_display_pose(
        bank, bar_mask(), POSES[0], 0, annotation())
    assert out["source"] == "none"
    assert out["pose"] is None


def test_auditable_bank_without_a_usable_known_row_never_falls_back():
    meta = known_metadata(meshes=("other", "other", "other"))
    bank = Bank(metadata=meta)
    out = partpoints.select_display_pose(bank, bar_mask(), POSES[0], 0,
                                         annotation())
    assert out["source"] == "none" and out["pose"] is None


def test_no_identity_pose_is_not_retained_as_a_fallback():
    bank = Bank(metadata={})
    out = partpoints.select_display_pose(bank, bar_mask(), None, None,
                                         annotation())
    assert out["source"] == "none" and out["pose"] is None


def test_first_hand_cache_does_not_keep_bank_instances_alive():
    partpoints._DISPLAY_POSE_CACHE.clear()
    bank = Bank()
    partpoints.select_display_pose(bank, bar_mask(), POSES[0], 0, annotation())
    ref = weakref.ref(bank)
    assert len(partpoints._DISPLAY_POSE_CACHE) == 1
    del bank
    gc.collect()
    assert ref() is None
    assert len(partpoints._DISPLAY_POSE_CACHE) == 0


def test_place_explanation_is_tip_only_and_carries_selection_provenance():
    out = partpoints.place_explanation(bar_mask(), selection(), annotation())
    assert out["status"] == "placed"
    assert out["point_set"] == "barrel_tip"
    assert out["experimental"] is False
    assert out["qualified"] is False
    assert out["accuracy_qualified"] is False
    assert out["decision_role"] == "display_only"
    assert out["display_pose"] == [0.0, 0.0, 0.0]
    assert out["pose_source"] == "best_first_hand"
    assert out["display_memory_index"] == 1
    assert [point["name"] for point in out["points"]] == ["barrel_tip"]


def test_place_explanation_has_explicit_withhold_statuses():
    missing_annotation = partpoints.place_explanation(bar_mask(), selection(), None)
    assert missing_annotation["status"] == "annotation_missing"

    missing_pose = partpoints.place_explanation(
        bar_mask(), partpoints._selection(), annotation())
    assert missing_pose["status"] == "no_first_hand_pose"

    missing_key = partpoints.place_explanation(
        bar_mask(), selection(POSES[1]), annotation(POSES[0]))
    assert missing_key["status"] == "missing_pose_key"

    ambiguous = partpoints.place_explanation(square_mask(), selection(), annotation())
    assert ambiguous["status"] == "orientation_ambiguous"
    assert ambiguous["points"] == []

    ann = annotation()
    ann["poses"][partpoints.pose_key(POSES[0])]["barrel_tip"][2] = 0
    invisible = partpoints.place_explanation(bar_mask(), selection(), ann)
    assert invisible["status"] == "missing_barrel_tip"
    assert invisible["points"] == []


def test_safe_explanation_contains_unexpected_errors(monkeypatch):
    monkeypatch.setattr(partpoints, "self_similarity",
                        lambda *args: (_ for _ in ()).throw(RuntimeError()))
    out = partpoints.place_explanation_safe(bar_mask(), selection(), annotation())
    assert out["status"] == "internal_error"
    assert out["points"] == []
