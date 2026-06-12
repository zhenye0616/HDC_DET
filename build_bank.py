"""Build the production memory bank from the rendered view sweep.

Encodes every silhouette in renders/ (alpha channel = mask) with the
canonical RFF encoder and saves the fine-grained bank (one memory per view)
plus pose labels to bank.npz.

Run:  uv run python build_bank.py
"""

import csv
import os

import numpy as np
from PIL import Image

from hdc import Bank, RFFEncoder, normalize_mask

RENDER_DIR = "renders"
OUT = "bank.npz"


def main():
    rows = list(csv.DictReader(open(os.path.join(RENDER_DIR,
                                                 "manifest.csv"))))
    enc = RFFEncoder()
    feats, poses = [], []
    for i, r in enumerate(rows):
        alpha = np.asarray(Image.open(
            os.path.join(RENDER_DIR, r["filename"])).getchannel("A")) > 127
        v = normalize_mask(alpha)
        if v is None:
            print(f"  WARNING: empty mask, skipping {r['filename']}")
            continue
        feats.append(v)
        poses.append((float(r["yaw_deg"]), float(r["pitch_deg"]),
                      float(r["roll_deg"])))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(rows)}")

    M = enc.encode(np.stack(feats))
    bank = Bank(M, np.array(poses), enc)
    bank.save(OUT)
    print(f"bank saved: {OUT}  ({M.shape[0]} memories x {M.shape[1]} dims, "
          f"{os.path.getsize(OUT) / 1e6:.0f} MB)")

    # self-retrieval check: every view must retrieve itself, except for
    # ties with pose-equivalent views whose input masks are identical
    # (Euler degeneracies + bilateral symmetry make these unavoidable
    # and harmless: detection is unaffected, pose is ambiguous only up
    # to the silhouette symmetry group, which Stage 3 resolves).
    F = np.stack(feats)
    sims = M @ M.T
    np.fill_diagonal(sims, -1)
    runner = sims.argmax(axis=1)
    runner_sim = sims[np.arange(len(M)), runner]
    tied = runner_sim >= 1.0 - 1e-4
    input_cos = np.einsum("nd,nd->n", F, F[runner])
    bad = tied & (input_cos < 0.9999)
    print(f"self-retrieval: {tied.sum()} views tie with a pose-equivalent "
          f"duplicate (identical input mask), {bad.sum()} tie with a "
          f"non-duplicate: {'PASS' if not bad.any() else 'FAIL'}")


if __name__ == "__main__":
    main()
