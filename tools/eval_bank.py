#!/usr/bin/env python3
"""Leakage-safe, source-group-aware evaluation for silhouette memory banks.

The evaluator consumes the frozen raw-mask corpus produced by
``tools/build_eval_corpus.py``.  It never mutates or canonicalizes corpus
artifacts itself; canonicalization remains the bank's responsibility.

Example::

    uv run python tools/eval_bank.py \
        --bank data/bank_clean.npz \
        --corpus footage/eval_corpus \
        --bank-manifest data/bank_clean.manifest.csv \
        --label-overrides footage/eval_corpus/label_overrides.csv \
        --output footage/eval_corpus/eval_clean.json \
        --queries-output footage/eval_corpus/eval_clean.queries.csv

By default, a shared ``source_group`` between an active bank memory and a
primary evaluation query is a hard error.  ``--exclude-overlap`` changes that
policy to leave-one-source-group-out scoring: same-group memories are removed
separately for each query before selecting its winner.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from hdc_det.bank_evaluator import (
    EvaluationError,
    evaluate,
    evaluate_bank,
    load_bank_manifest,
    load_label_overrides,
    roc_auc,
    sha256_file,
    validate_bank_manifest_binding,
    write_query_csv,
)
from hdc_det.hdc import Bank, LOOSE_THRESHOLD, STRICT_THRESHOLD
from hdc_det.mask_quality import QualityConfig
from hdc_det.output_safety import (
    assert_safe_output_path,
    assert_safe_output_paths,
)


def _write_json(report: Mapping[str, Any], path: str | None) -> None:
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path in (None, "-"):
        print(text, end="")
        return
    destination = assert_safe_output_path(
        path, role="bank evaluation report output"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bank", required=True, help="Bank .npz artifact")
    parser.add_argument(
        "--corpus",
        default="footage/eval_corpus",
        help="corpus root containing manifest.csv and mask paths",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="corpus manifest CSV (default: <corpus>/manifest.csv)",
    )
    parser.add_argument(
        "--bank-manifest", default=None, help="per-memory CSV/JSON/JSONL sidecar"
    )
    parser.add_argument(
        "--allow-unbound-bank-manifest",
        action="store_true",
        help=(
            "accept a trusted legacy sidecar only when every bank_sha256 is "
            "absent; wrong/partial hashes and memory_id mismatches still fail"
        ),
    )
    parser.add_argument(
        "--label-overrides",
        default=None,
        help="CSV with clip_id,label[,reason]; label may be pos/confuser/exclude",
    )
    parser.add_argument(
        "--include-family",
        action="append",
        default=[],
        help="only score this bank family (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--exclude-family",
        action="append",
        default=[],
        help="exclude this bank family (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--exclude-overlap",
        action="store_true",
        help="per query, exclude memories with the same source_group",
    )
    parser.add_argument(
        "--positive-only",
        action="store_true",
        help="allow a corpus without confusers (AUC/FPR remain unavailable)",
    )
    parser.add_argument(
        "--include-suspect",
        action="store_true",
        help="include suspect corpus rows in primary metrics",
    )
    parser.add_argument(
        "--qualified-only",
        action="store_true",
        help="exclude low-information masks from primary metrics",
    )
    parser.add_argument("--min-longest-side", type=int, default=12)
    parser.add_argument(
        "--min-largest-component-fraction", type=float, default=0.90
    )
    parser.add_argument("--max-component-count", type=int, default=None)
    parser.add_argument("--strict-threshold", type=float, default=STRICT_THRESHOLD)
    parser.add_argument("--loose-threshold", type=float, default=LOOSE_THRESHOLD)
    parser.add_argument(
        "--output", "-o", default="-", help="summary JSON path, or - for stdout"
    )
    parser.add_argument(
        "--queries-output", default=None, help="optional flat per-query CSV path"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    corpus = Path(args.corpus).resolve()
    manifest = Path(args.manifest).resolve() if args.manifest else corpus / "manifest.csv"
    try:
        requested_outputs = []
        if args.output not in (None, "-"):
            requested_outputs.append(args.output)
        if args.queries_output:
            requested_outputs.append(args.queries_output)
        assert_safe_output_paths(
            requested_outputs, role="bank evaluation output"
        )
        bank = Bank.load(args.bank)
        report = evaluate_bank(
            bank,
            manifest,
            corpus_root=corpus,
            bank_path=args.bank,
            bank_manifest_path=args.bank_manifest,
            allow_unbound_bank_manifest=args.allow_unbound_bank_manifest,
            label_overrides_path=args.label_overrides,
            include_families=args.include_family,
            exclude_families=args.exclude_family,
            exclude_overlap=args.exclude_overlap,
            positive_only=args.positive_only,
            include_suspect=args.include_suspect,
            qualified_only=args.qualified_only,
            quality_config=QualityConfig(
                min_longest_side=args.min_longest_side,
                min_largest_component_fraction=(
                    args.min_largest_component_fraction
                ),
                max_component_count=args.max_component_count,
            ),
            strict_threshold=args.strict_threshold,
            loose_threshold=args.loose_threshold,
        )
    except (EvaluationError, OSError, ValueError) as exc:
        raise SystemExit(f"evaluation refused: {exc}") from exc

    if args.queries_output:
        write_query_csv(report["queries"], args.queries_output)
    _write_json(report, args.output)
    if args.output not in (None, "-"):
        print(
            f"evaluated {report['counts']['primary_queries']} primary queries; "
            f"AUC={report['auc']} -> {Path(args.output).resolve()}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EvaluationError",
    "evaluate",
    "evaluate_bank",
    "load_bank_manifest",
    "load_label_overrides",
    "main",
    "roc_auc",
    "sha256_file",
    "validate_bank_manifest_binding",
    "write_query_csv",
]
