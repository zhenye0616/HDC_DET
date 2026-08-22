#!/usr/bin/env python3
"""Validate or losslessly convert a hash-bound open-asset registry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from hdc_det.asset_registry import (
    AssetRegistryError,
    load_asset_registry,
    registry_summary,
    write_asset_registry,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser(
        "validate", help="validate schema, cross-field policy, local files, and hashes"
    )
    validate.add_argument("--registry", required=True)

    convert = commands.add_parser(
        "convert", help="convert CSV to JSONL (or JSONL to CSV) and verify round-trip"
    )
    convert.add_argument("--registry", required=True)
    convert.add_argument("--out", required=True)
    return parser


def _print(value: object) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        records = load_asset_registry(args.registry)
        if args.command == "validate":
            result = registry_summary(records)
            result["registry"] = str(Path(args.registry).resolve())
            _print(result)
        elif args.command == "convert":
            source = Path(args.registry).resolve()
            destination = Path(args.out).resolve()
            if source.parent != destination.parent:
                raise AssetRegistryError(
                    "conversion output must share the input registry directory "
                    "because local_path values are registry-relative"
                )
            write_asset_registry(destination, records)
            round_tripped = load_asset_registry(destination)
            if round_tripped != records:
                destination.unlink(missing_ok=True)
                raise AssetRegistryError("conversion round-trip changed registry data")
            result = registry_summary(round_tripped)
            result.update(
                {
                    "converted": True,
                    "from": str(source),
                    "to": str(destination),
                }
            )
            _print(result)
        else:  # pragma: no cover - argparse enforces choices.
            raise AssertionError(args.command)
    except (AssetRegistryError, OSError, ValueError) as exc:
        raise SystemExit(f"asset registry operation refused: {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "main"]
