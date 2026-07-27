import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest


def _load_audit_mesh(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "bpy", types.ModuleType("bpy"))
    path = Path(__file__).parents[1] / "tools" / "audit_mesh.py"
    spec = importlib.util.spec_from_file_location("audit_mesh_for_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_metadata_duplicate_keys_fail_closed(tmp_path, monkeypatch):
    module = _load_audit_mesh(monkeypatch)
    metadata = tmp_path / "metadata.json"
    metadata.write_text('{"uid":"first","uid":"second"}')

    with pytest.raises(ValueError, match="duplicate JSON key 'uid'"):
        module.strict_load_json(metadata)


def test_license_binding_reports_mismatch_instead_of_claiming_success(
    tmp_path,
    monkeypatch,
):
    module = _load_audit_mesh(monkeypatch)
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({
        "uid": "model-uid",
        "license": {},
        "user": {"username": "author"},
    }))

    binding = module.api_binding(
        metadata,
        "model-uid",
        "https://creativecommons.org/licenses/by/4.0/",
        "CC-BY-4.0",
        "https://sketchfab.com/3d-models/test-model-model-uid",
    )

    assert binding["license_url_matches"] is False
    assert binding["license_url"] == ""
    assert binding["declared_license_id_matches"] is False


def test_surface_weighted_dimension_screen_ignores_subdivision_density(
    monkeypatch,
):
    module = _load_audit_mesh(monkeypatch)
    coarse_points = [(0, 0, 0), (4, 0, 0), (4, 2, 0), (0, 2, 0)]
    coarse_faces = [(0, 1, 2), (0, 2, 3)]
    subdivided_points = [*coarse_points, (2, 1, 0)]
    subdivided_faces = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]

    coarse = module.principal_extents(coarse_points, coarse_faces)
    subdivided = module.principal_extents(
        subdivided_points, subdivided_faces
    )

    assert coarse["middle_to_largest_ratio"] == pytest.approx(0.5)
    assert subdivided["middle_to_largest_ratio"] == pytest.approx(
        coarse["middle_to_largest_ratio"]
    )
