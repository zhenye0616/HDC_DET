#!/usr/bin/env python3
"""Build and evaluate an isolated Shahed-136 boundary-descriptor candidate.

Examples::

    uv run python tools/descriptor_ablation.py build \
      --render-sets data/open_assets/render_sets.csv \
      --artifact-out data/experiments/boundary_v1.npz \
      --sidecar-out data/experiments/boundary_v1.memories.csv \
      --report-out data/experiments/boundary_v1.build.json

    uv run python tools/descriptor_ablation.py evaluate \
      --artifact data/experiments/boundary_v1.npz \
      --frozen-corpus footage/eval_corpus_shahed136_negatives_v1 \
      --report-out data/experiments/boundary_v1.eval.json \
      --queries-out data/experiments/boundary_v1.queries.csv
"""

from __future__ import annotations

import argparse
from typing import Sequence

from hdc_det.consensus import ConsensusConfig
from hdc_det.descriptor_ablation import (
    build_descriptor_candidate,
    evaluate_descriptor_candidate,
)
from hdc_det.descriptor_weight_sweep import run_weight_sweep
from hdc_det.mask_quality import QualityConfig
from hdc_det.shape_descriptor import DescriptorConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser(
        "build", help="build a new clean descriptor candidate artifact"
    )
    build.add_argument("--render-sets", required=True)
    build.add_argument("--asset-registry", required=True)
    build.add_argument("--source-manifest")
    build.add_argument("--artifact-out", required=True)
    build.add_argument("--sidecar-out", required=True)
    build.add_argument("--report-out", required=True)
    build.add_argument("--distance-clip", type=float, default=8.0)
    build.add_argument("--boundary-sigma", type=float, default=2.0)
    build.add_argument("--distance-weight", type=float, default=0.50)
    build.add_argument("--orientation-weight", type=float, default=0.40)
    build.add_argument("--fill-weight", type=float, default=0.10)

    evaluate = commands.add_parser(
        "evaluate", help="evaluate max and consensus on a frozen corpus"
    )
    evaluate.add_argument("--artifact", required=True)
    evaluate.add_argument("--frozen-corpus", required=True)
    evaluate.add_argument("--report-out", required=True)
    evaluate.add_argument("--queries-out", required=True)
    evaluate.add_argument("--top-k", type=int, default=12)
    evaluate.add_argument("--pose-radius-deg", type=float, default=35.0)
    evaluate.add_argument("--pose-support-k", type=int, default=5)
    evaluate.add_argument("--min-pose-support", type=int, default=3)
    evaluate.add_argument("--min-lineages", type=int, default=2)
    evaluate.add_argument("--isolated-spike-gap", type=float, default=0.10)
    evaluate.add_argument("--min-longest-side", type=int, default=12)
    evaluate.add_argument(
        "--min-largest-component-fraction", type=float, default=0.90
    )

    weights = commands.add_parser(
        "weights",
        help=(
            "diagnostic-only fixed-grid and leave-one-source-group-out "
            "feature-weight sweep"
        ),
    )
    weights.add_argument("--artifact", required=True)
    weights.add_argument("--frozen-corpus", required=True)
    weights.add_argument(
        "--cache-out", required=True,
        help="new NPZ containing the three per-group similarity matrices",
    )
    weights.add_argument("--report-out", required=True)
    weights.add_argument("--predictions-out", required=True)
    weights.add_argument(
        "--grid-step", type=float, default=0.25,
        help="simplex step 1/n, n=2..10 (default: 0.25, 15 points + default)",
    )
    weights.add_argument("--batch-size", type=int, default=16)
    weights.add_argument("--min-longest-side", type=int, default=12)
    weights.add_argument(
        "--min-largest-component-fraction", type=float, default=0.90
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "build":
            outputs = build_descriptor_candidate(
                args.render_sets,
                artifact_out=args.artifact_out,
                sidecar_out=args.sidecar_out,
                report_out=args.report_out,
                source_manifest=args.source_manifest,
                asset_registry=args.asset_registry,
                descriptor_config=DescriptorConfig(
                    distance_clip=args.distance_clip,
                    boundary_sigma=args.boundary_sigma,
                    distance_weight=args.distance_weight,
                    orientation_weight=args.orientation_weight,
                    fill_weight=args.fill_weight,
                ),
            )
            print(f"descriptor artifact saved: {outputs[0]}")
            print(f"memory sidecar saved: {outputs[1]}")
            print(f"build report saved: {outputs[2]}")
        elif args.command == "evaluate":
            outputs = evaluate_descriptor_candidate(
                args.artifact,
                args.frozen_corpus,
                report_out=args.report_out,
                queries_out=args.queries_out,
                consensus_config=ConsensusConfig(
                    top_k=args.top_k,
                    pose_radius_deg=args.pose_radius_deg,
                    pose_support_k=args.pose_support_k,
                    min_pose_support=args.min_pose_support,
                    min_lineages=args.min_lineages,
                    isolated_spike_gap=args.isolated_spike_gap,
                ),
                quality_config=QualityConfig(
                    min_longest_side=args.min_longest_side,
                    min_largest_component_fraction=(
                        args.min_largest_component_fraction
                    ),
                ),
            )
            print(f"evaluation report saved: {outputs[0]}")
            print(f"query diagnostics saved: {outputs[1]}")
        elif args.command == "weights":
            outputs = run_weight_sweep(
                args.artifact,
                args.frozen_corpus,
                cache_out=args.cache_out,
                report_out=args.report_out,
                predictions_out=args.predictions_out,
                grid_step=args.grid_step,
                batch_size=args.batch_size,
                quality_config=QualityConfig(
                    min_longest_side=args.min_longest_side,
                    min_largest_component_fraction=(
                        args.min_largest_component_fraction
                    ),
                ),
            )
            print(f"group-similarity cache saved: {outputs[0]}")
            print(f"diagnostic report saved: {outputs[1]}")
            print(f"OOF predictions saved: {outputs[2]}")
            print("diagnostic only: no bank was promoted")
        else:  # pragma: no cover - argparse enforces choices.
            raise AssertionError(args.command)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"descriptor ablation refused: {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "main"]
