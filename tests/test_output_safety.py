from pathlib import Path
from types import SimpleNamespace

import pytest

from hdc_det import paths
from hdc_det.bank_evaluator import write_query_csv
from hdc_det.bank_builder import build as build_bank
from hdc_det.descriptor_ablation import _new_outputs as descriptor_new_outputs
from hdc_det.descriptor_weight_sweep import _new_outputs as weight_new_outputs
from hdc_det.multi_geometry_builder import _validate_outputs
from hdc_det.output_safety import (
    OutputSafetyError,
    assert_safe_output_path,
    assert_safe_output_paths,
)
from tools.eval_bank import _write_json


def _frozen(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / "freeze.json").write_text("{}\n", encoding="utf-8")
    return root


def test_shared_guard_refuses_live_and_known_immutable_artifacts(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    data = repo / "data"
    data.mkdir(parents=True)
    live = data / "bank.npz"
    monkeypatch.setattr(paths, "ROOT", str(repo))
    monkeypatch.setattr(paths, "BANK_PATH", str(live))

    with pytest.raises(OutputSafetyError, match="live bank"):
        assert_safe_output_path(live, repository_root=repo)
    with pytest.raises(OutputSafetyError, match="live bank"):
        assert_safe_output_path(live / "nested-output", repository_root=repo)
    with pytest.raises(OutputSafetyError, match="protected immutable"):
        assert_safe_output_path(
            data / "bank_v1.npz", repository_root=repo
        )
    with pytest.raises(OutputSafetyError, match="protected immutable"):
        assert_safe_output_path(
            data / "bank_shahed136_clean.manifest.csv",
            repository_root=repo,
        )


def test_shared_guard_refuses_frozen_ancestors_and_nested_descendants(tmp_path):
    frozen = _frozen(tmp_path / "frozen")
    with pytest.raises(OutputSafetyError, match="below frozen corpus marker"):
        assert_safe_output_path(frozen / "results" / "report.json")

    containing = tmp_path / "would-replace"
    _frozen(containing / "nested" / "benchmark")
    with pytest.raises(OutputSafetyError, match="containing nested frozen"):
        assert_safe_output_path(containing)

    safe = assert_safe_output_path(tmp_path / "experiments" / "report.json")
    assert safe == (tmp_path / "experiments" / "report.json").resolve()


def test_shared_guard_refuses_duplicate_and_caller_protected_paths(tmp_path):
    output = tmp_path / "candidate.npz"
    with pytest.raises(OutputSafetyError, match="must be distinct"):
        assert_safe_output_paths((output, output))
    with pytest.raises(OutputSafetyError, match="protected immutable"):
        assert_safe_output_path(
            output, protected_artifacts=(output,)
        )


def test_bank_builder_checks_bank_and_manifest_outputs_before_loading(tmp_path):
    frozen = _frozen(tmp_path / "frozen")
    base = {
        "clean": False,
        "reals": [],
        "mesh_id": "test-mesh",
    }
    with pytest.raises(OutputSafetyError, match="frozen corpus marker"):
        build_bank(SimpleNamespace(
            **base,
            out=str(frozen / "candidate.npz"),
            manifest_out=str(tmp_path / "candidate.csv"),
        ))
    with pytest.raises(OutputSafetyError, match="frozen corpus marker"):
        build_bank(SimpleNamespace(
            **base,
            out=str(tmp_path / "candidate.npz"),
            manifest_out=str(frozen / "candidate.csv"),
        ))


def test_bank_builder_refuses_duplicate_output_roles(tmp_path):
    output = tmp_path / "candidate.npz"
    with pytest.raises(OutputSafetyError, match="must be distinct"):
        build_bank(SimpleNamespace(
            clean=False,
            reals=[],
            mesh_id="test-mesh",
            out=str(output),
            manifest_out=str(output),
        ))


@pytest.mark.parametrize("unsafe_index", [0, 1, 2])
def test_multi_geometry_checks_every_output_against_frozen_tree(
    tmp_path, unsafe_index
):
    frozen = _frozen(tmp_path / "frozen")
    outputs = [
        tmp_path / "candidate.npz",
        tmp_path / "candidate.csv",
        tmp_path / "candidate.json",
    ]
    outputs[unsafe_index] = frozen / "nested" / outputs[unsafe_index].name
    with pytest.raises(OutputSafetyError, match="frozen corpus marker"):
        _validate_outputs(*outputs, overwrite=True)


def test_multi_geometry_outputs_cannot_replace_an_input_tree(tmp_path):
    render_input = tmp_path / "renders"
    render_input.mkdir()
    outputs = (
        render_input / "candidate.npz",
        tmp_path / "candidate.csv",
        tmp_path / "candidate.json",
    )
    with pytest.raises(OutputSafetyError, match="protected immutable artifact"):
        _validate_outputs(
            *outputs,
            overwrite=True,
            protected_inputs=(render_input,),
        )


@pytest.mark.parametrize("guard", [descriptor_new_outputs, weight_new_outputs])
def test_descriptor_paths_all_use_shared_frozen_guard(tmp_path, guard):
    frozen = _frozen(tmp_path / "frozen")
    with pytest.raises(OutputSafetyError, match="frozen corpus marker"):
        guard(
            tmp_path / "safe.npz",
            frozen / "reports" / "unsafe.json",
        )


def test_bank_evaluation_writers_refuse_frozen_outputs(tmp_path):
    frozen = _frozen(tmp_path / "frozen")
    with pytest.raises(OutputSafetyError, match="frozen corpus marker"):
        write_query_csv([], frozen / "queries.csv")
    with pytest.raises(OutputSafetyError, match="frozen corpus marker"):
        _write_json({}, str(frozen / "report.json"))
