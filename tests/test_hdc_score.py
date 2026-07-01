import numpy as np
from hdc import Bank, RFFEncoder, normalize_mask


def _tiny_bank():
    # small encoder for speed; seed is irrelevant to the equivalence test
    enc = RFFEncoder(dim=128, seed=7)
    masks = [np.zeros((20, 20), bool), np.zeros((20, 20), bool)]
    masks[0][2:18, 8:12] = True          # a thin vertical bar
    masks[1][8:12, 2:18] = True          # a thin horizontal bar
    rows = np.stack([enc.encode(normalize_mask(m))[0] for m in masks])
    poses = np.array([[0, -90, 0], [90, 0, 0]])
    return Bank(rows, poses, enc), masks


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


def test_empty_mask_returns_none():
    bank, _ = _tiny_bank()
    empty = np.zeros((20, 20), bool)
    assert bank._score_and_index(empty) is None
    assert bank.score(empty) is None
    assert bank.query(empty) is None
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
