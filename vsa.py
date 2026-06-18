# Vendored VSA (Vector Symbolic Architecture) HDC primitives.
#
# VERBATIM copy of the body below from HLDEO_AILEO_OD_Fusion:
#   detector_backend/benchmark/hdc.py @ commit bf0bc6b
# Renamed vsa.py only to avoid colliding with this repo's RFF hdc.py.
# DO NOT EDIT below the marker; sync from upstream and update the checksum
# test in tests/test_vsa.py if upstream changes.
# === BEGIN VENDORED BODY (verbatim HLDEO hdc.py; do not edit) ===
"""Canonical hyperdimensional-computing (VSA) primitives.

Three families are implemented *separately* and never silently mixed:

* **FHRR** (Fourier Holographic Reduced Representations) — unit-modulus complex
  phasors. bind = elementwise complex multiply (angle addition); unbind =
  multiply by conjugate; bundle = sum then renormalise to unit modulus;
  similarity = mean real part of the Hermitian product.
* **HRR** (real circular) — real Gaussian vectors. bind = circular convolution;
  unbind = circular correlation; bundle = sum; similarity = cosine.
* **MAP / bipolar** (Multiply-Add-Permute) — +-1 vectors. bind = Hadamard
  product; bundle = sign(sum) with seeded tie-breaking; similarity = cosine.

Everything is pure NumPy and seeded, so the benchmark numbers are reproducible.
A small :class:`AssociativeMemory` provides cleanup / nearest-prototype lookup
with a fixed prototype budget (used by the novelty experiment).

References: Plate 1995 (HRR), Gayler 2003 (MAP), Kanerva 2009 (hyperdimensional
computing), Frady/Kleyko/Sommer 2018 (FHRR/VSA capacity).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

FAMILIES = ("fhrr", "hrr", "map")


def make_rng(seed: int) -> np.random.Generator:
    """Deterministic generator. All randomness in the suite flows through this."""
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------- #
# FHRR — unit-modulus complex phasors
# --------------------------------------------------------------------------- #
def fhrr_random(dim: int, rng: np.random.Generator, n: int = 1) -> np.ndarray:
    """Return ``n`` random FHRR hypervectors of shape (n, dim) complex128."""
    ang = rng.uniform(-np.pi, np.pi, size=(n, dim))
    return np.exp(1j * ang)


def fhrr_bind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Binding = elementwise complex multiply (phase addition). Stays unit-mod."""
    return a * b


def fhrr_unbind(c: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Inverse of :func:`fhrr_bind`: multiply by the conjugate of ``b``."""
    return c * np.conjugate(b)


def fhrr_bundle(vs: np.ndarray) -> np.ndarray:
    """Superpose rows of ``vs`` (n, dim) then renormalise to unit modulus."""
    s = np.sum(vs, axis=0)
    mag = np.abs(s)
    mag[mag == 0.0] = 1.0
    return s / mag


def fhrr_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised real part of the Hermitian inner product, in roughly [-1, 1]."""
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    return float(np.real(np.sum(a * np.conjugate(b), axis=1)).mean() / a.shape[1])


# --------------------------------------------------------------------------- #
# HRR — real circular convolution
# --------------------------------------------------------------------------- #
def hrr_random(dim: int, rng: np.random.Generator, n: int = 1) -> np.ndarray:
    """Real Gaussian vectors with variance 1/dim (unit expected norm)."""
    return rng.normal(0.0, 1.0 / np.sqrt(dim), size=(n, dim))


def hrr_bind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Circular convolution via FFT."""
    return np.real(np.fft.ifft(np.fft.fft(a) * np.fft.fft(b)))


def hrr_unbind(c: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Circular correlation (approximate inverse of circular convolution)."""
    return np.real(np.fft.ifft(np.fft.fft(c) * np.conjugate(np.fft.fft(b))))


def hrr_bundle(vs: np.ndarray) -> np.ndarray:
    return np.sum(vs, axis=0)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.ravel(a).astype(np.float64)
    b = np.ravel(b).astype(np.float64)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def hrr_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return _cosine(a, b)


# --------------------------------------------------------------------------- #
# MAP / bipolar
# --------------------------------------------------------------------------- #
def map_random(dim: int, rng: np.random.Generator, n: int = 1) -> np.ndarray:
    """Random +-1 vectors, shape (n, dim) int8."""
    return rng.integers(0, 2, size=(n, dim), dtype=np.int8) * 2 - 1


def map_bind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Binding = Hadamard product (self-inverse)."""
    return a * b


def map_unbind(c: np.ndarray, b: np.ndarray) -> np.ndarray:
    return c * b  # Hadamard product is its own inverse for +-1 vectors


def map_bundle(vs: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Majority sign of the sum; exact-zero ties broken with a seeded random sign."""
    s = np.sum(vs.astype(np.int64), axis=0)
    out = np.sign(s).astype(np.int8)
    ties = out == 0
    if np.any(ties):
        r = rng if rng is not None else make_rng(0)
        out[ties] = r.integers(0, 2, size=int(ties.sum()), dtype=np.int8) * 2 - 1
    return out


def map_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return _cosine(a, b)


def cosine_matrix(q: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Vectorised cosine of one vector ``q`` (dim,) against rows of ``M`` (k, dim).

    This is the honest, elementwise/BLAS form of HDC similarity — no Python
    loops — so the measured per-query compute reflects real HDC cost.
    """
    q = np.ravel(q).astype(np.float64)
    Mf = M.astype(np.float64)
    qn = np.linalg.norm(q)
    Mn = np.linalg.norm(Mf, axis=1)
    denom = Mn * (qn if qn > 0 else 1.0)
    denom[denom == 0] = 1.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return (Mf @ q) / denom


def encode_batch_map(feats: np.ndarray, role_vecs: np.ndarray, level_book: np.ndarray,
                     rng: np.random.Generator) -> np.ndarray:
    """Vectorised MAP encoding of a batch of feature rows -> (n, dim) bipolar.

    feats (n, f) in [0, 1]; each feature bound to its role and bundled.
    """
    n, f = feats.shape
    dim = role_vecs.shape[1]
    levels = level_book.shape[0]
    idx = np.clip((feats * (levels - 1)).round().astype(int), 0, levels - 1)  # (n, f)
    acc = np.zeros((n, dim), dtype=np.int64)
    for j in range(f):                       # f is small (feature count), dim is large
        acc += role_vecs[j] * level_book[idx[:, j]]
    out = np.sign(acc).astype(np.int8)
    ties = out == 0
    if np.any(ties):
        out[ties] = rng.integers(0, 2, size=int(ties.sum()), dtype=np.int8) * 2 - 1
    return out


# --------------------------------------------------------------------------- #
# Family dispatch — lets experiments stay family-agnostic where useful
# --------------------------------------------------------------------------- #
_OPS = {
    "fhrr": dict(random=fhrr_random, bind=fhrr_bind, unbind=fhrr_unbind,
                 bundle=fhrr_bundle, similarity=fhrr_similarity, dtype="complex128"),
    "hrr": dict(random=hrr_random, bind=hrr_bind, unbind=hrr_unbind,
                bundle=hrr_bundle, similarity=hrr_similarity, dtype="float64"),
    "map": dict(random=map_random, bind=map_bind, unbind=map_unbind,
                bundle=map_bundle, similarity=map_similarity, dtype="int8"),
}


def ops(family: str) -> dict:
    if family not in _OPS:
        raise ValueError(f"unknown VSA family {family!r}; choose from {FAMILIES}")
    return _OPS[family]


# --------------------------------------------------------------------------- #
# Encoders used by the experiments
# --------------------------------------------------------------------------- #
def make_level_vectors(levels: int, dim: int, family: str, rng: np.random.Generator) -> np.ndarray:
    """A graded codebook for scalar features.

    Endpoints are independent random hypervectors; intermediate levels
    interpolate so neighbouring levels stay similar (a standard HDC thermometer
    / level encoding). For FHRR we interpolate the phase angle; for real
    families we interpolate then re-binarise (MAP) or keep real (HRR).
    """
    o = ops(family)
    lo = o["random"](dim, rng, 1)[0]
    hi = o["random"](dim, rng, 1)[0]
    out = []
    for i in range(levels):
        t = i / max(1, levels - 1)
        if family == "fhrr":
            a_lo, a_hi = np.angle(lo), np.angle(hi)
            # circular interpolation of phase
            d = np.angle(np.exp(1j * (a_hi - a_lo)))
            out.append(np.exp(1j * (a_lo + t * d)))
        elif family == "map":
            mix = (1 - t) * lo.astype(np.float64) + t * hi.astype(np.float64)
            out.append(np.where(mix >= 0, 1, -1).astype(np.int8))
        else:  # hrr
            out.append((1 - t) * lo + t * hi)
    return np.array(out)


def encode_vector(feat: np.ndarray, role_vecs: np.ndarray, level_book: np.ndarray,
                  family: str) -> np.ndarray:
    """Encode a real feature vector as a single hypervector.

    Each feature dimension i contributes ``bind(role_i, level(feat_i))``; the
    contributions are bundled. ``feat`` is expected pre-normalised to [0, 1].
    """
    o = ops(family)
    levels = level_book.shape[0]
    idx = np.clip((feat * (levels - 1)).round().astype(int), 0, levels - 1)
    bound = np.array([o["bind"](role_vecs[i], level_book[idx[i]]) for i in range(len(feat))])
    return o["bundle"](bound)


# --------------------------------------------------------------------------- #
# Associative / cleanup memory with a fixed prototype budget
# --------------------------------------------------------------------------- #
@dataclass
class AssociativeMemory:
    """Nearest-prototype memory used for cleanup and novelty detection.

    ``budget`` caps the number of stored prototypes (oldest evicted, FIFO),
    making the memory cost explicit and comparable to a fixed-size model.
    """

    family: str
    budget: int = 256
    _protos: list = field(default_factory=list)
    _labels: list = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self._protos)

    def add(self, vec: np.ndarray, label) -> None:
        self._protos.append(vec)
        self._labels.append(label)
        if len(self._protos) > self.budget:
            self._protos.pop(0)
            self._labels.pop(0)

    def _sim_all(self, vec: np.ndarray) -> np.ndarray:
        sim = ops(self.family)["similarity"]
        return np.array([sim(vec, p) for p in self._protos])

    def query(self, vec: np.ndarray):
        """Return (label, score) of the most similar stored prototype."""
        if not self._protos:
            return None, -np.inf
        sims = self._sim_all(vec)
        j = int(np.argmax(sims))
        return self._labels[j], float(sims[j])

    def max_similarity(self, vec: np.ndarray) -> float:
        """Top similarity to any prototype (novelty score = -this)."""
        if not self._protos:
            return -np.inf
        return float(np.max(self._sim_all(vec)))


# --------------------------------------------------------------------------- #
# Corruption model shared by the radiation experiment
# --------------------------------------------------------------------------- #
def corrupt_map(vec: np.ndarray, frac: float, rng: np.random.Generator) -> np.ndarray:
    """Flip a fraction of +-1 symbols (semantic bit flips)."""
    out = vec.copy()
    n = int(round(frac * out.size))
    if n <= 0:
        return out
    idx = rng.choice(out.size, size=n, replace=False)
    out[idx] *= -1
    return out


def corrupt_fhrr(vec: np.ndarray, frac: float, rng: np.random.Generator) -> np.ndarray:
    """Randomise the phase of a fraction of phasors."""
    out = vec.copy()
    n = int(round(frac * out.size))
    if n <= 0:
        return out
    idx = rng.choice(out.size, size=n, replace=False)
    out[idx] = np.exp(1j * rng.uniform(-np.pi, np.pi, size=n))
    return out
