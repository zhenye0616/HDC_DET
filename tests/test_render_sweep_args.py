import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


class _Parser:
    def error(self, message: str) -> None:
        raise ValueError(message)


def _load_render_sweep(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "bpy", types.ModuleType("bpy"))
    mathutils = types.ModuleType("mathutils")
    mathutils.Euler = object
    mathutils.Matrix = object
    monkeypatch.setitem(sys.modules, "mathutils", mathutils)
    path = Path(__file__).parents[1] / "tools" / "render_sweep.py"
    spec = importlib.util.spec_from_file_location("render_sweep_for_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _args(model: Path, **identity: str) -> SimpleNamespace:
    return SimpleNamespace(
        model=str(model),
        res=64,
        yaw_step=15.0,
        pitch_step=15.0,
        roll_step=30.0,
        align_x=0.0,
        align_y=0.0,
        align_z=0.0,
        mesh_id=identity.get("mesh_id", ""),
        mesh_lineage=identity.get("mesh_lineage", ""),
        asset_id=identity.get("asset_id", ""),
    )


def test_render_sweep_requires_nonempty_provenance_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_render_sweep(monkeypatch)
    model = tmp_path / "model.stl"
    model.write_bytes(b"mesh")

    with pytest.raises(ValueError, match="must all be supplied"):
        module.validate_args(_args(model), _Parser())
    with pytest.raises(ValueError, match="must all be supplied"):
        module.validate_args(
            _args(model, mesh_id="mesh", mesh_lineage="lineage", asset_id=" "),
            _Parser(),
        )

    module.validate_args(
        _args(
            model,
            mesh_id="mesh",
            mesh_lineage="lineage",
            asset_id="asset",
        ),
        _Parser(),
    )
