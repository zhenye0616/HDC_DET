"""HDC silhouette matching engine — canonical module.

Pipeline contract (must be bit-identical between bank construction and
runtime queries):
  binary mask -> bbox crop -> aspect-preserving resize to CANON x CANON
  -> binarize -> flatten -> L2 normalize -> RFF encode -> cosine vs bank.

Encoder: random Fourier features approximating the Gaussian kernel
k(x, y) = exp(-GAMMA * ||x - y||^2), per OnlineHD. One encoder, one bank;
matching fidelity is controlled by thresholds on the similarity score
(strict/loose), calibrated in calibrate.py.
"""

import numpy as np
from PIL import Image

CANON = 64
GAMMA = 2.0
DIM = 10_240
SEED = 7
# Recalibrated on real sky/sea footage (2026-06-24): small dark drones segment
# at most ~0.74 (never 0.78); cloud junk tails to ~0.69. Loose 0.60 rejects
# the cloud bulk (p90 ~0.52) while keeping mid/strong drones; strict 0.70
# stays above the cloud max and flags the well-segmented drones.
STRICT_THRESHOLD = 0.70
LOOSE_THRESHOLD = 0.60


def normalize_mask(mask):
    """Binary HxW mask -> L2-normalized float32 vector of CANON*CANON.
    Returns None for an empty mask."""
    mask = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    s = CANON / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    im = Image.fromarray((m * np.uint8(255))).resize((nw, nh),
                                                     Image.BILINEAR)
    canvas = Image.new("L", (CANON, CANON), 0)
    canvas.paste(im, ((CANON - nw) // 2, (CANON - nh) // 2))
    v = (np.asarray(canvas, dtype=np.float32) > 127).astype(np.float32).ravel()
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


class RFFEncoder:
    """h = cos(Wx + phi), W ~ N(0, 2*gamma), phi ~ U[0, 2pi).
    E[cos_sim(h(x), h(y))] = exp(-gamma * ||x - y||^2)."""

    def __init__(self, dim=DIM, gamma=GAMMA, input_dim=CANON * CANON,
                 seed=SEED):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, np.sqrt(2.0 * gamma),
                            (dim, input_dim)).astype(np.float32)
        self.phi = rng.uniform(0.0, 2.0 * np.pi, dim).astype(np.float32)
        self.dim, self.gamma = dim, gamma

    def encode(self, X):
        """(n, input_dim) -> (n, dim) unit-norm hypervectors."""
        X = np.atleast_2d(X)
        H = np.cos(X @ self.W.T + self.phi)
        return H / np.linalg.norm(H, axis=1, keepdims=True)


class Bank:
    """Fine-grained memory bank: one hypervector per rendered view."""

    def __init__(self, memories, poses, encoder):
        self.M = memories            # (n_mem, dim), unit rows
        self.poses = poses           # (n_mem, 3) yaw/pitch/roll deg
        self.encoder = encoder

    def _score_and_index(self, mask):
        """Binary mask -> (best_score, best_index) or None for empty mask.
        Single definition of the raw similarity score + its argmax."""
        v = normalize_mask(mask)
        if v is None:
            return None
        sims = self.M @ self.encoder.encode(v)[0]
        i = int(np.argmax(sims))
        return float(sims[i]), i

    def _topk_entries(self, sims, k):
        n = len(sims)
        k = max(1, min(int(k), n))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        out = []
        for i in idx:
            score = float(sims[i])
            if score >= STRICT_THRESHOLD:
                verdict = "MATCH_STRICT"
            elif score >= LOOSE_THRESHOLD:
                verdict = "MATCH_LOOSE"
            else:
                verdict = "REJECT"
            out.append({
                "score": score,
                "verdict": verdict,
                "pose": tuple(self.poses[int(i)]),
                "index": int(i),
            })
        return out

    def topk(self, mask, k=12):
        """Binary mask -> top-K HDC candidates with score, verdict, pose, index."""
        v = normalize_mask(mask)
        if v is None:
            return []
        sims = self.M @ self.encoder.encode(v)[0]
        return self._topk_entries(sims, k)

    def topk_batch(self, masks, k=12):
        """`topk` for many masks at once: one batched encode plus one bank
        matmul instead of a GEMV pair per mask. Returns one candidate list per
        input mask ([] for empty masks). Scores can differ from per-mask
        `topk` in the last float32 ULP (GEMM vs GEMV kernels)."""
        vecs, cols = [], []
        for i, mask in enumerate(masks):
            v = normalize_mask(mask)
            if v is not None:
                vecs.append(v)
                cols.append(i)
        out = [[] for _ in masks]
        if not vecs:
            return out
        sims = self.M @ self.encoder.encode(np.stack(vecs)).T   # (n_mem, n)
        for col, i in enumerate(cols):
            out[i] = self._topk_entries(sims[:, col], k)
        return out

    def score(self, mask):
        """Raw best similarity score (no thresholds). None for empty mask."""
        r = self._score_and_index(mask)
        return None if r is None else r[0]

    def query(self, mask):
        """Binary mask -> (score, verdict, best_pose). Verdict per the
        strict/loose table; None for an empty mask."""
        r = self._score_and_index(mask)
        if r is None:
            return None
        score, i = r
        if score >= STRICT_THRESHOLD:
            verdict = "MATCH_STRICT"        # high confidence: airframe
        elif score >= LOOSE_THRESHOLD:
            verdict = "MATCH_LOOSE"         # drone-like: track & re-query
        else:
            verdict = "REJECT"
        return score, verdict, tuple(self.poses[i])

    def save(self, path):
        np.savez_compressed(path, M=self.M.astype(np.float16),
                            poses=self.poses,
                            dim=self.encoder.dim, gamma=self.encoder.gamma,
                            seed=SEED, canon=CANON,
                            strict=STRICT_THRESHOLD, loose=LOOSE_THRESHOLD)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        enc = RFFEncoder(dim=int(z["dim"]), gamma=float(z["gamma"]),
                         seed=int(z["seed"]))
        return cls(z["M"].astype(np.float32), z["poses"], enc)
