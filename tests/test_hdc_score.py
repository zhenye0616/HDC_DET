import numpy as np
from hdc_det.hdc import Bank, RFFEncoder, normalize_mask


def _tiny_bank():
    # small encoder for speed; seed is irrelevant to the equivalence test
    enc = RFFEncoder(dim=128, seed=7)
    masks = [np.zeros((20, 20), bool), np.zeros((20, 20), bool)]
    masks[0][2:18, 8:12] = True          # a thin vertical bar
    masks[1][8:12, 2:18] = True          # a thin horizontal bar
    rows = np.stack([enc.encode(normalize_mask(m))[0] for m in masks])
    poses = np.array([[0, -90, 0], [90, 0, 0]])
    return Bank(rows, poses, enc), masks


def _exact_bank(gamma=2.0, metadata=None):
    masks = [np.zeros((20, 20), bool), np.zeros((20, 20), bool)]
    masks[0][2:18, 8:12] = True          # a thin vertical bar
    masks[1][8:12, 2:18] = True          # a thin horizontal bar
    rows = np.stack([normalize_mask(mask) for mask in masks])
    poses = np.array([[0, -90, 0], [90, 0, 0]])
    return (Bank(rows, poses, encoder=None, sources=["a", "b"],
                 representation="exact_cosine", gamma=gamma,
                 metadata=metadata), masks)


def test_score_matches_legacy_expression():
    bank, masks = _tiny_bank()
    q = masks[0]
    legacy = float((bank.M @ bank.encoder.encode(normalize_mask(q))[0]).max())
    assert bank.score(q) == legacy


def test_query_score_equals_score_and_pose_from_argmax():
    bank, masks = _tiny_bank()
    q = masks[1]
    score, _, pose = bank.query(q)
    assert score == bank.score(q)
    si = bank._score_and_index(q)
    assert si is not None and pose == tuple(bank.poses[si[1]])


def test_query_with_index_reports_exact_winning_memory_and_preserves_query():
    bank, masks = _exact_bank()

    indexed = bank.query_with_index(masks[1])

    assert indexed is not None
    score, verdict, pose, memory_index = indexed
    assert memory_index == 1
    assert pose == tuple(bank.poses[memory_index])
    assert (score, verdict, pose) == bank.query(masks[1])


def test_empty_mask_returns_none():
    bank, _ = _tiny_bank()
    empty = np.zeros((20, 20), bool)
    assert bank._score_and_index(empty) is None
    assert bank.score(empty) is None
    assert bank.query(empty) is None
    assert bank.query_with_index(empty) is None
    assert bank.topk(empty) == []


def test_topk_returns_sorted_candidates_with_indices():
    bank, masks = _tiny_bank()
    out = bank.topk(masks[0], k=2)

    assert len(out) == 2
    assert out[0]["score"] >= out[1]["score"]
    assert out[0]["index"] == 0
    assert out[0]["pose"] == tuple(bank.poses[0])


def test_topk_batch_matches_per_mask_topk():
    bank, masks = _tiny_bank()
    empty = np.zeros((20, 20), bool)
    queries = [masks[0], empty, masks[1]]

    batched = bank.topk_batch(queries, k=2)

    assert batched[1] == []
    for q, got in ((masks[0], batched[0]), (masks[1], batched[2])):
        single = bank.topk(q, k=2)
        assert [c["index"] for c in got] == [c["index"] for c in single]
        assert [c["verdict"] for c in got] == [c["verdict"] for c in single]
        for g, s in zip(got, single):
            assert abs(g["score"] - s["score"]) < 1e-6


def test_exact_score_vector_is_gaussian_transform_of_cosine():
    gamma = 1.25
    bank, masks = _exact_bank(gamma=gamma)
    query = masks[0]
    v = normalize_mask(query)
    expected_cosines = bank.M @ v
    expected_scores = np.exp(-2.0 * gamma * (1.0 - expected_cosines))

    np.testing.assert_allclose(bank.raw_cosine_vector(query),
                               expected_cosines, rtol=0, atol=1e-7)
    np.testing.assert_allclose(bank.score_vector(query), expected_scores,
                               rtol=1e-6, atol=1e-7)
    assert bank.score(query) == float(expected_scores.max())
    assert bank.query(query)[2] == tuple(bank.poses[0])


def test_exact_topk_surfaces_cosine_and_per_row_metadata():
    metadata = {
        "mesh_id": np.array(["mesh-a", "mesh-b"]),
        "quality": np.array([0.9, 0.4], dtype=np.float32),
    }
    bank, masks = _exact_bank(metadata=metadata)

    first = bank.topk(masks[0], k=1)[0]

    assert first["index"] == 0
    assert first["cosine"] == bank.raw_cosine_vector(masks[0])[0]
    assert first["mesh_id"] == "mesh-a"
    assert first["metadata"]["quality"] == metadata["quality"][0]


def test_score_vectors_empty_and_rff_raw_cosine_contract():
    rff_bank, _ = _tiny_bank()
    exact_bank, _ = _exact_bank()
    empty = np.zeros((20, 20), bool)

    assert rff_bank.raw_cosine_vector(np.ones((2, 2), bool)) is None
    assert rff_bank.score_vector(empty) is None
    assert exact_bank.raw_cosine_vector(empty) is None
    assert exact_bank.score_vector(empty) is None
