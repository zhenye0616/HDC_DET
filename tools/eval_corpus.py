#!/usr/bin/env python3
"""Manage provenance-bound evaluation corpora.

Subcommands:

``sources-validate``
    Validate source IDs, leakage groups, asset paths, and exact hashes.
``ingest-mask``
    Add one full-frame manual negative mask to mutable candidate staging.
``freeze``
    Apply a complete clip policy, dedupe/cap, and atomically freeze corpora.
``verify``
    Recompute every bound source/file/mask hash and frozen count.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from hdc_det.eval_corpus import (
    CorpusError,
    freeze_corpora,
    ingest_manual_mask,
    validate_source_registry,
    verify_frozen_corpus,
)


def _print(value) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser(
        "sources-validate", help="validate a source registry and asset hashes"
    )
    validate.add_argument("--sources", required=True)

    ingest = commands.add_parser(
        "ingest-mask", help="ingest one full-frame manual negative mask"
    )
    ingest.add_argument("--sources", required=True)
    ingest.add_argument("--candidate", required=True)
    ingest.add_argument("--source-id", required=True)
    ingest.add_argument("--mask", required=True)
    ingest.add_argument(
        "--negative-kind",
        required=True,
        choices=("object_confuser", "segmentation_junk"),
    )
    ingest.add_argument("--object-class", default="")
    ingest.add_argument("--junk-type", default="")
    ingest.add_argument("--frame", type=int, default=0)
    ingest.add_argument("--row", type=int, default=None)
    ingest.add_argument("--sample-id", default=None)
    ingest.add_argument("--suspect", action="store_true")
    ingest.add_argument(
        "--review-status",
        choices=("pending", "accepted", "rejected"),
        default="pending",
    )
    ingest.add_argument("--reviewer-id", default="")
    ingest.add_argument("--reviewed-at", default="")

    freeze = commands.add_parser(
        "freeze", help="atomically create a hash-bound frozen corpus"
    )
    freeze.add_argument("--sources", required=True)
    freeze.add_argument(
        "--corpus",
        action="append",
        required=True,
        help="candidate/base corpus root or manifest; repeat for multiple inputs",
    )
    freeze.add_argument("--clip-policy", required=True)
    freeze.add_argument("--out", required=True)
    freeze.add_argument("--freeze-id", required=True)
    freeze.add_argument("--max-per-source-group", required=True, type=int)

    verify = commands.add_parser(
        "verify", help="verify a frozen corpus's complete hash contract"
    )
    verify.add_argument("--corpus", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "sources-validate":
            sources = validate_source_registry(args.sources)
            _print(
                {
                    "valid": True,
                    "source_count": len(sources),
                    "source_group_count": len(
                        {source["source_group"] for source in sources}
                    ),
                    "sources": sources,
                }
            )
        elif args.command == "ingest-mask":
            record = ingest_manual_mask(
                args.sources,
                args.candidate,
                source_id=args.source_id,
                mask_path=args.mask,
                negative_kind=args.negative_kind,
                object_class=args.object_class,
                junk_type=args.junk_type,
                frame=args.frame,
                row=args.row,
                sample_id=args.sample_id,
                suspect=args.suspect,
                review_status=args.review_status,
                reviewer_id=args.reviewer_id,
                reviewed_at=args.reviewed_at,
            )
            _print({"ingested": True, "record": record})
        elif args.command == "freeze":
            result = freeze_corpora(
                args.sources,
                args.corpus,
                args.clip_policy,
                args.out,
                freeze_id=args.freeze_id,
                max_per_source_group=args.max_per_source_group,
            )
            _print(
                {
                    "frozen": True,
                    "path": str(Path(args.out).resolve()),
                    "freeze": result,
                }
            )
        elif args.command == "verify":
            _print(verify_frozen_corpus(args.corpus))
        else:  # pragma: no cover - argparse enforces the command choices.
            raise AssertionError(args.command)
    except (CorpusError, OSError, ValueError) as exc:
        raise SystemExit(f"corpus operation refused: {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "main"]
