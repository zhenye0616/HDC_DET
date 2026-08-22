"""Pipeline contract for the display-only T-72 barrel explanation."""

import numpy as np

from hdc_det import partpoints, pipeline
from hdc_det.trackio import serialize_frame


MESH = partpoints.FIRST_HAND_MESH_ID
KNOWN_POSE = (30.0, 0.0, 0.0)
ESTIMATED_POSE = (0.0, 0.0, 0.0)


def _bar_mask(h=120, w=200):
    mask = np.zeros((h, w), dtype=bool)
    mask[40:80, 20:120] = True
    mask[56:64, 120:190] = True
    return mask


def _annotation():
    rows = {
        "barrel_tip": [60.0, 32.0, 1],
        "barrel_mid": [45.0, 32.0, 1],
        "barrel_base": [30.0, 32.0, 1],
    }
    return {
        "schema_version": partpoints.SCHEMA_VERSION,
        "canon": 64,
        "mesh_id": MESH,
        "render_manifest_sha256": partpoints.FIRST_HAND_RENDER_MANIFEST_SHA256,
        "_source_sha256": partpoints.FIRST_HAND_SIDECAR_SHA256,
        "point_part": {
            "barrel_tip": "BARREL",
            "barrel_mid": "BARREL",
            "barrel_base": "BARREL",
        },
        "poses": {
            partpoints.pose_key(KNOWN_POSE): dict(rows),
            partpoints.pose_key(ESTIMATED_POSE): dict(rows),
        },
    }


class _Predictor:
    def __init__(self, mask):
        self.mask = np.asarray(mask, dtype=bool)

    def init_state(self, video_path, offload_video_to_cpu=True):
        return {}

    def add_new_points_or_box(self, state, frame_idx, obj_id, box):
        assert frame_idx == 0

    def propagate_in_video(self, state):
        logits = self.mask.astype(np.float32) * 10.0 - 5.0
        yield 0, [1], [logits]

    def reset_state(self, state):
        pass


class _MixedBank:
    """Estimated identity winner plus a lower-scoring first-hand render."""

    def __init__(self, *, score=0.91, verdict="MATCH_STRICT"):
        self.poses = np.asarray([KNOWN_POSE, ESTIMATED_POSE], dtype=np.float32)
        self.metadata = {
            "family": np.asarray(["render", "real"]),
            "pose_confidence": np.asarray(["known", "estimated"]),
            "mesh_id": np.asarray([MESH, ""]),
            "source_group": np.asarray([f"render:{MESH}", "real:event"]),
            "memory_id": np.asarray([f"render:{MESH}:known", "real:event:0"]),
            # Deliberately wrong target labels: provenance selection must not
            # consult either field.
            "class_id": np.asarray(["shahed_136", "shahed_136"]),
            "variant": np.asarray(["shahed_136", "legacy_unreviewed"]),
            "alias_count": np.asarray([4, 0]),
        }
        self.identity_score = score
        self.identity_verdict = verdict
        self.score_vector_calls = 0

    def query_with_index(self, mask):
        return (self.identity_score, self.identity_verdict,
                ESTIMATED_POSE, 1)

    def score_vector(self, mask):
        self.score_vector_calls += 1
        return np.asarray([0.82, self.identity_score], dtype=float)


def _run(bank, mask=None, annotation=None):
    mask = _bar_mask() if mask is None else mask
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    records = pipeline.segment_and_match(
        [(0, rgb)],
        [20, 40, 190, 80],
        bank,
        _Predictor(mask),
        part_annotation=_annotation() if annotation is None else annotation,
    )
    assert len(records) == 1
    return records[0]


def test_estimated_identity_and_first_hand_display_pose_stay_separate():
    bank = _MixedBank()
    record = _run(bank)

    # These are the unrestricted identity result and must remain authoritative.
    assert record["score"] == 0.91
    assert record["verdict"] == "MATCH_STRICT"
    assert record["pose"] == [0.0, 0.0, 0.0]
    assert record["memory_index"] == 1

    explanation = record["part_points"]
    assert bank.score_vector_calls == 1
    assert explanation["status"] == "placed"
    assert explanation["point_set"] == "barrel_tip"
    assert explanation["experimental"] is False
    assert explanation["qualified"] is False
    assert explanation["accuracy_qualified"] is False
    assert explanation["decision_role"] == "display_only"
    assert explanation["identity_pose"] == record["pose"]
    assert explanation["display_pose"] == [30.0, 0.0, 0.0]
    assert explanation["pose_source"] == "best_first_hand"
    assert explanation["pose_confidence"] == "known"
    assert explanation["display_memory_index"] == 0
    assert explanation["display_score"] == 0.82
    assert explanation["alias_count"] == 4
    assert [point["name"] for point in explanation["points"]] == [
        "barrel_tip"
    ]

    serialized = serialize_frame(record)["segments"][0]
    assert serialized["pose"] == [0.0, 0.0, 0.0]
    assert serialized["memory_index"] == 1
    assert serialized["part_points"]["display_pose"] == [30.0, 0.0, 0.0]


def test_reject_point_is_downgraded_in_the_serialized_payload():
    record = _run(_MixedBank(score=0.41, verdict="REJECT"))

    assert record["verdict"] == "REJECT"
    assert record["pose"] == [0.0, 0.0, 0.0]
    explanation = serialize_frame(record)["segments"][0]["part_points"]
    assert explanation["status"] == "placed"
    assert explanation["evidence"] == "low"
    assert explanation["pose_source"] == "best_first_hand"
    assert len(explanation["points"]) == 1
    point = explanation["points"][0]
    assert point["name"] == "barrel_like_tip"
    assert point["part"] == "SHAPE"
    assert point["label"] == "BARREL-LIKE TIP"
    assert point["identified"] is False


def test_refined_crop_coordinates_are_withheld_before_selection(monkeypatch):
    raw = np.zeros((64, 64), dtype=bool)
    raw[20:30, 20:30] = True
    crop_space = np.zeros((32, 32), dtype=bool)
    crop_space[8:24, 4:28] = True

    monkeypatch.setattr(
        pipeline,
        "refine_silhouette",
        lambda rgb, mask: (crop_space, True, "refined"),
    )

    def selection_must_not_run(*args, **kwargs):
        raise AssertionError("refined crop coordinates reached placement")

    monkeypatch.setattr(pipeline, "select_display_pose", selection_must_not_run)
    record = _run(_MixedBank(), mask=raw)

    assert record["refined"] is True
    assert record["match_source"] == "otsu_refined"
    assert record["part_points"] == {
        "status": "refined_coordinates_unsupported",
        "point_set": "barrel_tip",
        "experimental": False,
        "qualified": False,
        "accuracy_qualified": False,
        "decision_role": "display_only",
        "identity_pose": [0.0, 0.0, 0.0],
        "display_pose": None,
        "pose_source": "none",
        "pose_confidence": None,
        "display_memory_index": None,
        "display_score": None,
        "display_margin": None,
        "alias_count": None,
        "gate": None,
        "threshold": 0.6,
        "blocked": False,
        "points": [],
    }


def test_removed_all_point_env_cannot_expand_the_runtime_payload(monkeypatch):
    monkeypatch.setenv("HDC_PART_POINT_SET", "all")
    annotation = _annotation()
    rows = annotation["poses"][partpoints.pose_key(KNOWN_POSE)]
    rows.update({
        "hull_front": [35.0, 32.0, 1],
        "hull_rear": [25.0, 32.0, 1],
    })
    annotation["point_part"].update({
        "hull_front": "HULL", "hull_rear": "HULL",
    })

    explanation = _run(_MixedBank(), annotation=annotation)["part_points"]

    assert explanation["point_set"] == "barrel_tip"
    assert explanation["experimental"] is False
    assert explanation["qualified"] is False
    assert explanation["accuracy_qualified"] is False
    assert explanation["decision_role"] == "display_only"
    assert explanation["status"] == "placed"
    assert [point["name"] for point in explanation["points"]] == [
        "barrel_tip"
    ]


def test_missing_tip_never_substitutes_an_unqualified_sidecar_marker():
    annotation = _annotation()
    rows = annotation["poses"][partpoints.pose_key(KNOWN_POSE)]
    rows["barrel_tip"][2] = 0
    rows["hull_front"] = [35.0, 32.0, 1]
    annotation["point_part"]["hull_front"] = "HULL"

    explanation = _run(_MixedBank(), annotation=annotation)["part_points"]

    assert explanation["status"] == "missing_barrel_tip"
    assert explanation["points"] == []


def test_removed_all_point_env_does_not_change_reject_downgrade(monkeypatch):
    monkeypatch.setenv("HDC_PART_POINT_SET", "all")
    explanation = _run(
        _MixedBank(score=0.41, verdict="REJECT")
    )["part_points"]

    points = explanation["points"]
    assert explanation["status"] == "placed"
    assert explanation["evidence"] == "low"
    assert len(points) == 1
    assert points[0]["name"] == "barrel_like_tip"
    assert points[0]["part"] == "SHAPE"
    assert points[0]["label"] == "BARREL-LIKE TIP"
    assert points[0]["identified"] is False


class _MetadataFreeBank:
    def query_with_index(self, mask):
        return (0.91, "MATCH_STRICT", ESTIMATED_POSE, 0)


def test_metadata_free_runtime_bank_withholds_pose_projection():
    explanation = _run(_MetadataFreeBank())["part_points"]

    assert explanation["status"] == "no_first_hand_pose"
    assert explanation["pose_source"] == "none"
    assert explanation["display_pose"] is None
    assert explanation["points"] == []
