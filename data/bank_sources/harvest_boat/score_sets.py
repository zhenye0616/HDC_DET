"""Score harvested mask sets against a bank; print per-set distributions."""
import argparse
import os

import numpy as np
from PIL import Image

from hdc_det import paths
from hdc_det.hdc import Bank


def accepted_names(harvest_dir):
    accept = os.path.join(harvest_dir, "accept.txt")
    if os.path.exists(accept):
        with open(accept) as f:
            return [l.strip() for l in f
                    if l.strip() and not l.startswith("#")]
    return sorted(os.listdir(os.path.join(harvest_dir, "sil")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--sets", nargs="+", required=True,
                    help="label=harvest_dir pairs")
    args = ap.parse_args()

    bank = Bank.load(paths.resolve_bank_path(args.bank))
    for spec in args.sets:
        label, d = spec.split("=", 1)
        scores = []
        for name in accepted_names(d):
            m = np.array(Image.open(
                os.path.join(d, "sil", name)).convert("L")) > 0
            q = bank.query(m)
            if q is not None:
                scores.append(float(q[0]))
        s = np.array(scores)
        if not len(s):
            print(f"{label:12s} n=0")
            continue
        print(f"{label:12s} n={len(s):3d}  min={s.min():.3f} "
              f"p10={np.percentile(s,10):.3f} med={np.median(s):.3f} "
              f"p90={np.percentile(s,90):.3f} max={s.max():.3f}  "
              f">=0.70: {(s>=0.70).mean():.0%}  >=0.60: {(s>=0.60).mean():.0%} "
              f">=0.50: {(s>=0.50).mean():.0%}")


if __name__ == "__main__":
    main()
