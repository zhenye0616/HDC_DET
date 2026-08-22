"""The feature-point overlay must be invisible to the detection verdict.

Runs the identical clip through segment_and_match twice -- once with no
annotation, once with a real one that places points on every frame -- and
requires that every decision-bearing field, and the pooled video decision
itself, come out bit-identical. Only the additive `part_points` key may differ.

Deterministic: the fake predictor and fake bank script the whole run, so any
divergence is caused by the overlay and nothing else.
"""
import numpy as np

from hdc_det.hdc import CANON
from hdc_det import partpoints
from hdc_det.pipeline import segment_and_match
from hdc_det.video_goal import TemporalRule, runtime_video_decision

H = W = 64
SOURCE_INDICES = [5, 6, 7, 8, 9, 10, 11]
SEED_BOX = [10, 10, 20, 20]
POSE = (10.0, 0.0, 0.0)
POSE_KEY = partpoints.pose_key(POSE)

# A one-sided protrusion, so the outline is rotationally unambiguous and the
# gate lets points through -- the case most likely to perturb anything.
SPEC = (20, 34, 14, 44)


def _logits(spec):
    arr = np.zeros((H, W), dtype=np.float32)
    if spec is not None:
        y0, y1, x0, x1 = spec
        arr[y0:y1, x0:x1] = 5.0
        arr[y0 + 4:y0 + 8, x1:x1 + 14] = 5.0      # protrusion
    return [arr]


class FakePredictor:
    def __init__(self):
        self.seed_frame = 0

    def init_state(self, video_path=None, **kw):
        return {"video_path": video_path}

    def add_new_points_or_box(self, state, frame_idx, obj_id, box):
        self.seed_frame = frame_idx

    def propagate_in_video(self, state, start_frame_idx=None, reverse=False):
        start = self.seed_frame if start_frame_idx is None else start_frame_idx
        rows = (range(start, -1, -1) if reverse
                else range(start, len(SOURCE_INDICES)))
        for row in rows:
            yield row, [1], _logits(SPEC)

    def reset_state(self, state):
        pass


class FakeBank:
    """Pinned first-hand row, with scores high enough to confirm."""

    def __init__(self):
        self.poses = np.asarray([POSE], dtype=np.float32)
        self.metadata = {
            "family": np.asarray(["render"]),
            "pose_confidence": np.asarray(["known"]),
            "mesh_id": np.asarray([partpoints.FIRST_HAND_MESH_ID]),
            "source_group": np.asarray(
                [f"render:{partpoints.FIRST_HAND_MESH_ID}"]
            ),
            "memory_id": np.asarray(
                [f"render:{partpoints.FIRST_HAND_MESH_ID}:known"]
            ),
            "alias_count": np.asarray([1]),
        }
        self.queried_masks = []

    def query_with_index(self, mask):
        self.queried_masks.append(mask)
        return (0.83, "MATCH_STRICT", POSE, 0)


def _annotation():
    rows = {}
    for i, name in enumerate(("barrel_tip", "barrel_mid", "barrel_base")):
        rows[name] = [10.0 + 6 * i, 30.0, 1]
    for i in range(1, 9):
        rows[f"wheelA{i}"] = [12.0 + 4 * i, 40.0, 1]
    part = {"barrel_tip": "BARREL", "barrel_mid": "BARREL",
            "barrel_base": "BARREL"}
    part.update({f"wheelA{i}": "WHEELS" for i in range(1, 9)})
    return {"schema_version": partpoints.SCHEMA_VERSION, "canon": CANON,
            "mesh_id": partpoints.FIRST_HAND_MESH_ID,
            "render_manifest_sha256":
                partpoints.FIRST_HAND_RENDER_MANIFEST_SHA256,
            "_source_sha256": partpoints.FIRST_HAND_SIDECAR_SHA256,
            "point_part": part, "poses": {POSE_KEY: rows}}


def _run(annotation, bank=None):
    frames = [(idx, np.zeros((H, W, 3), dtype=np.uint8))
              for idx in SOURCE_INDICES]
    bank = FakeBank() if bank is None else bank
    return segment_and_match(frames, SEED_BOX, bank, FakePredictor(),
                             seed_frame=0, part_annotation=annotation)


DECISION_FIELDS = ("index", "track_id", "track_alive", "bbox", "area",
                   "score", "verdict", "pose", "polygon", "match_polygon",
                   "match_source", "refined", "quality", "memory_index")


def test_records_are_identical_except_for_the_added_key():
    plain = _run(None)
    with_points = _run(_annotation())
    assert len(plain) == len(with_points)
    for a, b in zip(plain, with_points):
        assert set(b) - set(a) <= {"part_points"}
        for field in DECISION_FIELDS:
            assert a.get(field) == b.get(field), field


def test_the_overlay_actually_engaged():
    """Guards the test above from passing vacuously."""
    with_points = _run(_annotation())
    placed = [r for r in with_points if r.get("part_points")
              and r["part_points"]["points"]]
    assert placed, "no points were placed; the isolation test proves nothing"


def test_pooled_video_decision_is_unchanged():
    def decide(records):
        # production passes raw records (serialize_frame drops `quality`,
        # which the eligibility gate reads)
        return runtime_video_decision(
            records,
            TemporalRule(threshold=0.68, window_observations=7, min_hits=4),
            min_video_observations=1, min_bbox_longest_side=0,
            min_largest_component_fraction=0.0)

    plain = decide(_run(None))
    annotated = decide(_run(_annotation()))
    assert plain == annotated
    assert plain.get("confirmed") is True, "fixture must reach confirmation"


def test_runtime_overlay_does_not_mutate_the_mask_handed_to_the_bank():
    """Exercise the real pipeline API rather than a retired placement shim."""
    bank = FakeBank()
    _run(_annotation(), bank=bank)
    assert len(bank.queried_masks) == len(SOURCE_INDICES)
    expected = _logits(SPEC)[0] > 0
    for queried in bank.queried_masks:
        assert np.array_equal(queried, expected)


def test_runtime_payload_cannot_be_expanded_by_the_removed_env_flag(monkeypatch):
    monkeypatch.setenv("HDC_PART_POINT_SET", "all")
    records = _run(_annotation())
    for record in records:
        explanation = record["part_points"]
        assert explanation["point_set"] == "barrel_tip"
        assert explanation["experimental"] is False
        assert explanation["qualified"] is False
        assert explanation["accuracy_qualified"] is False
        assert explanation["decision_role"] == "display_only"
        assert [p["name"] for p in explanation["points"]] == ["barrel_tip"]
