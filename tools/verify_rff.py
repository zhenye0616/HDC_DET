"""Empirical verification that the finite-D RFF encoder reproduces the
exact-kernel results that calibrate.py used to pick gamma and thresholds.

Checks, at D = 10,240 and gamma = 2:
  1. Pointwise similarity error: RFF cosine vs exp(-gamma d^2) on view pairs.
  2. Max-vs-bank scores for degraded-true and distractor queries (the
     quantities thresholds act on): error + population stats vs exact.
  3. AUC with the real encoder vs the exact-kernel AUC (0.9788).

Run:  uv run python verify_rff.py
"""

import os

import numpy as np

from hdc_det.hdc import RFFEncoder, GAMMA, DIM

from hdc_det import paths
z = np.load(os.path.join(paths.CALIBRATION_DIR, "features.npz"),
            allow_pickle=True)
X, X_deg, X_dis = z["X"], z["X_deg"], z["X_dis"]
n = len(X)
rng = np.random.default_rng(1)

enc = RFFEncoder()
H = enc.encode(X)
H_deg = enc.encode(X_deg)
H_dis = enc.encode(X_dis)

# 1. pointwise pairwise error on sampled view pairs
i = rng.integers(0, n, 100_000)
j = rng.integers(0, n, 100_000)
keep = i != j
i, j = i[keep], j[keep]
exact = np.exp(-GAMMA * np.clip(2 - 2 * np.einsum("nd,nd->n", X[i], X[j]),
                                0, None))
approx = np.einsum("nd,nd->n", H[i], H[j])
err = approx - exact
print(f"D={DIM}, gamma={GAMMA}")
print(f"pointwise similarity error ({len(i)} pairs): "
      f"mean {err.mean():+.5f}  std {err.std():.5f}  "
      f"p99 |err| {np.quantile(np.abs(err), 0.99):.5f}  "
      f"max |err| {np.abs(err).max():.5f}")

# 2. max-vs-bank scores (what the thresholds act on)
def exact_max(Q):
    d2 = np.clip(2 - 2 * (Q @ X.T), 0, None)
    return np.exp(-GAMMA * d2).max(1)

def rff_max(Hq):
    return (Hq @ H.T).max(1)

for name, Q, Hq in (("degraded-true", X_deg, H_deg),
                    ("distractor   ", X_dis, H_dis)):
    e, a = exact_max(Q), rff_max(Hq)
    d = a - e
    print(f"{name} max-score error: mean {d.mean():+.5f}  std {d.std():.5f}"
          f"  max |err| {np.abs(d).max():.5f}")
    print(f"  exact: med {np.median(e):.3f} p05 {np.quantile(e, .05):.3f} "
          f"p95 {np.quantile(e, .95):.3f}")
    print(f"  RFF  : med {np.median(a):.3f} p05 {np.quantile(a, .05):.3f} "
          f"p95 {np.quantile(a, .95):.3f}")

# 3. AUC with the real encoder
s = np.r_[rff_max(H_deg), rff_max(H_dis)]
y = np.r_[np.ones(len(H_deg)), np.zeros(len(H_dis))]
order = np.argsort(s)
ranks = np.empty(len(s))
ranks[order] = np.arange(1, len(s) + 1)
n1, n0 = len(H_deg), len(H_dis)
auc = (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
print(f"AUC with RFF encoder: {auc:.4f}  (exact kernel: 0.9788)")

# threshold crossings: queries whose verdict band changes exact -> RFF
for thr, label in ((0.78, "strict"), (0.48, "loose")):
    for name, Q, Hq in (("degraded-true", X_deg, H_deg),
                        ("distractor", X_dis, H_dis)):
        e, a = exact_max(Q), rff_max(Hq)
        flipped = int(((e >= thr) != (a >= thr)).sum())
        print(f"{label} threshold {thr}: {flipped}/{len(e)} {name} queries "
              f"change side")
