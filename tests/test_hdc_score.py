import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from hdc import Bank, RFFEncoder, normalize_mask, STRICT_THRESHOLD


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
    score, verdict, pose = bank.query(q)
    assert score == bank.score(q)
    si = bank._score_and_index(q)
    assert si is not None and pose == tuple(bank.poses[si[1]])


def test_empty_mask_returns_none():
    bank, _ = _tiny_bank()
    empty = np.zeros((20, 20), bool)
    assert bank._score_and_index(empty) is None
    assert bank.score(empty) is None
    assert bank.query(empty) is None
