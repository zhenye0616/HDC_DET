import os, sys, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import vsa

UPSTREAM_SHA = "1d23c2aa98c062d1ae9a3c67d7060fda227923119d759055847d8d3bed73a02a"
MARKER = b"# === BEGIN VENDORED BODY (verbatim HLDEO hdc.py; do not edit) ===\n"


def test_vendored_body_matches_upstream_checksum():
    raw = open(os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "vsa.py"), "rb").read()
    assert raw.count(MARKER) == 1            # exactly one body marker
    body = raw[raw.index(MARKER) + len(MARKER):]
    assert hashlib.sha256(body).hexdigest() == UPSTREAM_SHA


def test_map_primitives_smoke():
    rng = vsa.make_rng(0)
    v = vsa.map_random(64, rng, 1)[0]
    # self-cosine is 1.0
    assert abs(vsa.cosine_matrix(v, v[None, :])[0] - 1.0) < 1e-9
    # encode_batch_map yields bipolar vectors of the right shape
    roles = vsa.map_random(64, rng, 3)
    book = vsa.make_level_vectors(8, 64, "map", rng)
    hv = vsa.encode_batch_map(np.array([[0.1, 0.5, 0.9]]), roles, book, rng)
    assert hv.shape == (1, 64) and set(np.unique(hv)).issubset({-1, 1})


def test_associative_memory_query():
    rng = vsa.make_rng(1)
    mem = vsa.AssociativeMemory("map", budget=8)
    a = vsa.map_random(64, rng, 1)[0]
    mem.add(a, "x")
    label, score = mem.query(a)
    assert label == "x" and score > 0.99
