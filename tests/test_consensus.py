import json

import numpy as np
import pytest

from hdc_det.consensus import (
    ConsensusConfig,
    pose_distances_deg,
    score_consensus,
)
from hdc_det.hdc import Bank, normalize_mask


def _two_lineage_fixture():
    # Matching pose grids from two independently audited model lineages.
    poses = np.array([
        [0, 0, 0],
        [15, 0, 0],
        [345, 0, 0],
        [0, 15, 0],
        [0, 0, 0],
        [15, 0, 0],
        [345, 0, 0],
        [0, 15, 0],
    ], dtype=float)
    metadata = {
        "mesh_id": np.array(["mesh-a"] * 4 + ["mesh-b"] * 4),
        "source_group": np.array(["sweep-a"] * 4 + ["sweep-b"] * 4),
        "lineage_id": np.array(["lineage-a"] * 4 + ["lineage-b"] * 4),
    }
    return poses, metadata


def test_coherent_neighborhood_beats_higher_isolated_maximum():
    poses, metadata = _two_lineage_fixture()
    coherent = np.array([0.91, 0.88, 0.86, 0.85,
                         0.89, 0.87, 0.84, 0.82])
    isolated = np.array([0.96, 0.25, 0.22, 0.20,
                         0.35, 0.30, 0.28, 0.25])
    config = ConsensusConfig(pose_support_k=4, min_pose_support=3)

    true_result = score_consensus(
        coherent, poses=poses, metadata=metadata, config=config
    )
    confuser_result = score_consensus(
        isolated, poses=poses, metadata=metadata, config=config
    )

    assert confuser_result.max_score > true_result.max_score
    assert true_result.consensus_score > confuser_result.consensus_score
    assert true_result.pose_support.support_count == 4
    assert true_result.lineage_support.labels == ("lineage-a", "lineage-b")
    assert true_result.isolated_spike is False
    assert confuser_result.isolated_spike is True


def test_lineage_vote_is_one_best_memory_per_audited_lineage():
    poses, metadata = _two_lineage_fixture()
    scores = np.array([0.90, 0.88, 0.87, 0.86,
                       0.70, 0.69, 0.68, 0.67])

    result = score_consensus(scores, poses=poses, metadata=metadata)

    assert result.lineage_support.indices == (0, 4)
    assert result.lineage_support.scores == (0.9, 0.7)
    assert result.lineage_support.score == pytest.approx(0.8)
    assert result.consensus_score == pytest.approx(0.8)


def test_distant_other_lineage_does_not_cross_confirm_winning_pose():
    poses = np.array([
        [0, 0, 0], [15, 0, 0], [345, 0, 0],
        [120, 0, 0], [135, 0, 0], [105, 0, 0],
    ], dtype=float)
    metadata = {
        "mesh_id": ["mesh-a"] * 3 + ["mesh-b"] * 3,
        "lineage_id": ["lineage-a"] * 3 + ["lineage-b"] * 3,
    }
    scores = np.array([0.95, 0.86, 0.84, 0.93, 0.90, 0.88])

    result = score_consensus(scores, poses=poses, metadata=metadata)

    assert result.pose_support.available is True
    assert result.lineage_support.available is False
    assert result.lineage_support.labels == ("lineage-a",)
    assert result.consensus_score is None


def test_missing_audited_lineage_fails_closed_but_keeps_max_diagnostics():
    poses, metadata = _two_lineage_fixture()
    scores = np.array([0.91, 0.88, 0.86, 0.85,
                       0.89, 0.87, 0.84, 0.82])
    metadata.pop("lineage_id")

    result = score_consensus(scores, poses=poses, metadata=metadata)

    assert result.available is False
    assert result.consensus_score is None
    assert result.isolated_spike is None
    assert result.max_score == scores.max()
    assert result.max_index == int(scores.argmax())
    assert result.pose_support.available is True
    assert result.lineage_support.available is False
    assert "audited geometry-lineage metadata is missing" in (
        result.unavailable_reasons
    )


def test_mesh_ids_are_not_silently_treated_as_independent_lineages():
    poses, metadata = _two_lineage_fixture()
    scores = np.linspace(0.9, 0.7, len(poses))
    metadata.pop("lineage_id")

    result = score_consensus(scores, poses=poses, metadata=metadata)

    assert result.model_key == "mesh_id"
    assert result.lineage_key is None
    assert result.lineage_support.available is False


def test_pose_aliases_use_orientation_distance_not_euler_coordinate_distance():
    poses = np.array([
        [0, -90, 0],
        [180, 90, 180],
        [15, -90, 0],
    ])

    distances = pose_distances_deg(poses, poses[0])

    assert distances[0] == pytest.approx(0.0, abs=1e-6)
    assert distances[1] == pytest.approx(0.0, abs=1e-6)
    assert distances[2] == pytest.approx(15.0, abs=1e-6)


def test_diagnostics_are_json_safe_and_expose_source_diversity():
    poses, metadata = _two_lineage_fixture()
    scores = np.array([0.91, 0.88, 0.86, 0.85,
                       0.89, 0.87, 0.84, 0.82])

    payload = score_consensus(scores, poses=poses, metadata=metadata).as_dict()

    assert payload["max_score"] == 0.91
    assert payload["topk_unique_sources"] == ["sweep-a", "sweep-b"]
    assert payload["pose_support"]["support_count"] >= 3
    assert json.loads(json.dumps(payload)) == payload


def test_bank_convenience_preserves_legacy_max_and_does_not_apply_verdicts():
    masks = []
    for offset in (0, 1, 2):
        mask = np.zeros((24, 24), dtype=bool)
        mask[5 + offset:19, 9:15] = True
        masks.append(mask)
    rows = np.stack([normalize_mask(mask) for mask in masks])
    bank = Bank(
        rows,
        np.array([[0, 0, 0], [15, 0, 0], [345, 0, 0]]),
        representation="exact_cosine",
        metadata={
            "mesh_id": np.array(["mesh-a"] * 3),
            "lineage_id": np.array(["lineage-a"] * 3),
        },
    )

    result = bank.consensus(masks[0])

    assert result.max_score == bank.score(masks[0])
    assert result.consensus_score is None  # one lineage cannot cross-confirm
    assert not hasattr(result, "verdict")
    assert bank.consensus(np.zeros((10, 10), dtype=bool)) is None


@pytest.mark.parametrize(
    "scores,poses,metadata,message",
    [
        ([], None, None, "non-empty one-dimensional"),
        ([0.9, np.nan], None, None, "only finite"),
        ([0.9, 0.8], [[0, 0, 0]], None, "shape"),
        ([0.9, 0.8], None, {"mesh_id": ["a"]}, "one value per memory"),
    ],
)
def test_invalid_inputs_fail_loudly(scores, poses, metadata, message):
    with pytest.raises(ValueError, match=message):
        score_consensus(scores, poses=poses, metadata=metadata)
