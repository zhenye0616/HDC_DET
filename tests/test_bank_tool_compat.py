"""Compatibility contract for the thin offline bank CLI wrappers."""

import build_bank
import eval_bank

from hdc_det import bank_builder, bank_evaluator


def test_build_bank_wrapper_reexports_package_api():
    assert build_bank.build is bank_builder.build
    assert build_bank.dedupe_with_aliases is bank_builder.dedupe_with_aliases
    assert (
        build_bank.SOURCE_MANIFEST_FIELDS
        is bank_builder.SOURCE_MANIFEST_FIELDS
    )
    assert build_bank.make_parser().prog


def test_eval_bank_wrapper_reexports_package_api():
    assert eval_bank.EvaluationError is bank_evaluator.EvaluationError
    assert eval_bank.evaluate is bank_evaluator.evaluate
    assert eval_bank.evaluate_bank is bank_evaluator.evaluate_bank
    assert eval_bank.load_bank_manifest is bank_evaluator.load_bank_manifest
    assert eval_bank.write_query_csv is bank_evaluator.write_query_csv
    assert eval_bank.build_parser().prog
