"""Compare two fixed descriptor artifacts on reviewed Commons held-out masks."""

from __future__ import annotations

import argparse
from pathlib import Path

from hdc_det.heldout_positive_eval import evaluate_fixed_artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segmentation-root", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--report-out", type=Path, required=True)
    parser.add_argument("--queries-out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report, queries = evaluate_fixed_artifacts(
        args.segmentation_root,
        args.baseline,
        args.candidate,
        report_out=args.report_out,
        queries_out=args.queries_out,
    )
    print(f"report: {report}")
    print(f"queries: {queries}")
    print("tuning performed: false")
    print("fixed artifacts modified: false")


if __name__ == "__main__":
    main()
