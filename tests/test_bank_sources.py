import numpy as np
import pytest

from hdc_det.hdc import Bank, RFFEncoder, CANON, normalize_mask


@pytest.fixture(scope="module")
def enc():
    return RFFEncoder(dim=256)


def _mask(seed):
    rng = np.random.default_rng(seed)
    m = np.zeros((40, 40), dtype=bool)
    m[10:30, 8:32] = rng.random((20, 24)) > 0.3
    return m


def test_sources_roundtrip(tmp_path, enc):
    F = np.stack([normalize_mask(_mask(s)) for s in (1, 2, 3)])
    M = enc.encode(F)
    poses = np.array([(0.0, 0.0, 0.0)] * 3)
    sources = ["render", "render_aug", "real:webphoto"]
    bank = Bank(M, poses, enc, sources)
    path = tmp_path / "b.npz"
    bank.save(path)
    loaded = Bank.load(path)
    assert list(loaded.sources) == sources
    top = loaded.topk(_mask(1), k=1)
    assert top[0]["source"] in sources


def test_load_without_sources_defaults_to_render(tmp_path, enc):
    from hdc_det.hdc import SEED
    F = np.stack([normalize_mask(_mask(4))])
    M = enc.encode(F)
    path = tmp_path / "old.npz"
    np.savez_compressed(path, M=M.astype(np.float16),
                        poses=np.array([(0.0, 0.0, 0.0)]),
                        dim=enc.dim, gamma=enc.gamma, seed=SEED, canon=CANON,
                        strict=0.7, loose=0.5)
    loaded = Bank.load(path)
    assert list(loaded.sources) == ["render"]


def test_exact_bank_roundtrip_preserves_float32_features_and_metadata(tmp_path):
    F = np.stack([normalize_mask(_mask(s)) for s in (5, 6)])
    poses = np.array([(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)])
    metadata = {
        "mesh_id": np.array(["shahed-a", "shahed-b"]),
        "source_group": np.array(["render-a", "photo-b"]),
        "pose_confidence": np.array([1.0, 0.75], dtype=np.float32),
        "asset_xy": np.array([[10, 20], [30, 40]], dtype=np.int32),
    }
    bank = Bank(F, poses, encoder=None, sources=["render", "real:web"],
                representation="exact_cosine", gamma=1.5,
                metadata=metadata)
    path = tmp_path / "exact.npz"

    bank.save(path)
    with np.load(path, allow_pickle=False) as artifact:
        assert artifact["M"].dtype == np.float32
        assert artifact["representation"].item() == "exact_cosine"
        assert all(artifact[key].dtype.kind != "O" for key in artifact.files)

    loaded = Bank.load(path)
    assert loaded.representation == "exact_cosine"
    assert loaded.encoder is None
    assert loaded.gamma == 1.5
    np.testing.assert_array_equal(loaded.M, F)
    np.testing.assert_array_equal(loaded.poses, poses)
    assert list(loaded.sources) == ["render", "real:web"]
    assert set(loaded.metadata) == set(metadata)
    for key in metadata:
        np.testing.assert_array_equal(loaded.metadata[key], metadata[key])

    detail = loaded.topk(_mask(5), k=1)[0]
    assert detail["mesh_id"] == "shahed-a"
    assert detail["asset_xy"] == [10, 20]
    assert detail["cosine"] is not None


def test_rff_custom_seed_and_input_dim_roundtrip(tmp_path):
    enc = RFFEncoder(dim=31, gamma=0.75, input_dim=17, seed=1234)
    rng = np.random.default_rng(44)
    inputs = rng.normal(size=(2, enc.input_dim)).astype(np.float32)
    M = enc.encode(inputs)
    bank = Bank(M, np.zeros((2, 3)), enc, ["one", "two"])
    path = tmp_path / "custom-rff.npz"

    bank.save(path)
    loaded = Bank.load(path)

    assert loaded.representation == "rff"
    assert loaded.encoder.seed == 1234
    assert loaded.encoder.input_dim == 17
    assert loaded.encoder.dim == 31
    assert loaded.encoder.gamma == 0.75
    np.testing.assert_array_equal(loaded.encoder.W, enc.W)
    np.testing.assert_array_equal(loaded.encoder.phi, enc.phi)


def test_bank_rejects_pickle_backed_metadata():
    F = np.stack([normalize_mask(_mask(7))])
    poses = np.zeros((1, 3))

    with pytest.raises(TypeError, match="string or numeric"):
        Bank(F, poses, encoder=None, representation="exact_cosine",
             metadata={"unsafe": np.array([{"x": 1}], dtype=object)})
