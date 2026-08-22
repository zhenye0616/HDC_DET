"""Build a silhouette memory bank with reproducible provenance.

The default invocation preserves the v2 bank behavior (renders, degraded
renders, and optional ``--reals`` directories encoded with RFF).  ``--clean``
builds the leakage-auditable Shahed-136 baseline: clean renders plus only
reviewed, accepted source-manifest rows, with no degraded bank exemplars.

Examples::

    uv run python tools/build_bank.py --no-aug --reals harvest/photos
    uv run python tools/build_bank.py --clean --representation exact_cosine \
        --mesh-id shahed136_mesh_a --source-manifest clean_sources.csv \
        --manifest-out data/bank_clean.manifest.csv \
        --out data/bank_clean.npz
"""

from __future__ import annotations

import argparse

from hdc_det import paths
from hdc_det.bank_builder import (
    AUG_MODES,
    AUG_ROLL_STEP,
    AUG_YAW_STEP,
    BANK_SPLITS,
    INCLUDED_REQUIRED_FIELDS,
    OUTPUT_FIELDS,
    POSE_FIELDS,
    SOURCE_FAMILIES,
    SOURCE_MANIFEST_FIELDS,
    TARGET_CLASS_ID,
    assign_source_poses,
    aug_features,
    build,
    dedupe,
    dedupe_with_aliases,
    degrade,
    load_reals,
    load_renders,
    load_source_manifest,
    validate_unique_memory_ids,
)
from hdc_det.hdc import Bank, CANON, GAMMA, RFFEncoder, normalize_mask


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-aug", action="store_true",
                        help="legacy option: omit degraded render memories")
    parser.add_argument(
        "--reals", nargs="*", default=[],
        help="legacy harvest dirs (sil/ + accept.txt) or plain mask-PNG dirs",
    )
    parser.add_argument("--out", default=paths.BANK_PATH)
    parser.add_argument(
        "--representation", choices=("rff", "exact_cosine"), default="rff",
        help="bank feature representation (default preserves legacy RFF)",
    )
    parser.add_argument(
        "--clean", action="store_true",
        help="Shahed-136 clean mode: no augs or unmanifested real masks",
    )
    parser.add_argument(
        "--source-manifest",
        help="reviewed real/drawing CSV; relative mask paths resolve from CSV",
    )
    parser.add_argument(
        "--asset-registry",
        help="optional strict asset registry binding source asset IDs and groups",
    )
    parser.add_argument(
        "--manifest-out",
        help="per-retained-memory CSV (default: <out>.manifest.csv)",
    )
    parser.add_argument(
        "--mesh-id",
        help=("stable identity of the render-sweep geometry; required by "
              "--clean, legacy mode falls back to legacy_mesh"),
    )
    parser.add_argument(
        "--renders-dir", default=paths.RENDERS_DIR,
        help="render PNG directory containing manifest.csv",
    )
    parser.add_argument(
        "--no-renders", action="store_true",
        help="build from --reals silhouettes only (no render sweep exists "
             "for this class); poses are left unassigned",
    )
    parser.add_argument(
        "--render-dedupe-threshold", type=float, default=None,
        help=("aggressive canonical-cosine prune for render/render_aug "
              "memories only (real memories are never pruned); dropped rows "
              "stay in the manifest as aliases. Canonical cosine 0.9737 "
              "equals public score 0.90 at gamma=2. Default: off"),
    )
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--rff-dim", type=int, default=10_240)
    parser.add_argument("--rff-seed", type=int, default=7)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
