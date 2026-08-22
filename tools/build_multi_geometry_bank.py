"""Build a clean Shahed-136 multi-geometry candidate bank.

All three outputs are required and the live ``data/bank.npz`` path is refused.

Example::

    uv run python tools/build_multi_geometry_bank.py \
        --render-sets data/open_assets/render_sets.csv \
        --source-manifest data/bank_sources/clean_sources.csv \
        --out data/candidates/shahed136_multi_v1.npz \
        --sidecar-out data/candidates/shahed136_multi_v1.memories.csv \
        --report-out data/candidates/shahed136_multi_v1.build.json
"""

from __future__ import annotations

import argparse

from hdc_det.hdc import GAMMA
from hdc_det.multi_geometry_builder import build_candidate


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build an exact-cosine candidate bank from at least two audited "
            "independent mesh lineages."
        )
    )
    parser.add_argument(
        "--render-sets",
        "--render-set-manifest",
        dest="render_sets",
        required=True,
        help="reviewed render-set CSV",
    )
    parser.add_argument(
        "--source-manifest",
        help="optional reviewed Shahed-136 real/drawing source CSV",
    )
    parser.add_argument(
        "--asset-registry",
        required=True,
        help="hash-verified open-asset registry binding each accepted mesh",
    )
    parser.add_argument(
        "--out", required=True,
        help="explicit non-live candidate .npz output",
    )
    parser.add_argument(
        "--sidecar-out", required=True,
        help="explicit per-memory provenance .csv output",
    )
    parser.add_argument(
        "--report-out", required=True,
        help="explicit SHA-bound build report .json output",
    )
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing candidate outputs (live bank is still refused)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    bank, sidecar, report = build_candidate(
        args.render_sets,
        out=args.out,
        sidecar_out=args.sidecar_out,
        report_out=args.report_out,
        source_manifest=args.source_manifest,
        asset_registry=args.asset_registry,
        gamma=args.gamma,
        overwrite=args.overwrite,
    )
    print(f"candidate bank saved: {bank}")
    print(f"memory sidecar saved: {sidecar}")
    print(f"build report saved: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
