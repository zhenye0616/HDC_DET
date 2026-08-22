"""Upgrade existing render sweeps to per-PNG provenance schema 2."""

from __future__ import annotations

import argparse
import json

from hdc_det.render_upgrade import upgrade_render_sweep_v1


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "render_dirs",
        nargs="+",
        help="schema-1 render directories to upgrade in place",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="required acknowledgement that manifest/config metadata will change",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    if not args.in_place:
        raise SystemExit("refusing metadata rewrite without --in-place")
    for directory in args.render_dirs:
        print(json.dumps(upgrade_render_sweep_v1(directory), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
