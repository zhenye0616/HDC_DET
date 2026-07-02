import os
import zipfile

import pytest

import pack_runtime


HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_module_closure_includes_lazy_imports():
    # Regression: the 2026-07-01 zip shipped without roi_zoom.py because the
    # import happens inside build_motion_guided_sam2; the closure must walk
    # function-level imports too.
    mods = pack_runtime.module_closure(HERE, seeds=("server", "track_video"))
    assert "roi_zoom" in mods
    assert "sam2_guided" in mods
    assert "temporal" in mods
    assert "vsa" in mods          # imported by temporal, two hops from seeds


def test_module_closure_rejects_missing_module(tmp_path):
    (tmp_path / "a.py").write_text("import b\n")
    (tmp_path / "b.py").write_text("import numpy\nfrom missing_local import x\n")
    (tmp_path / "missing_local.py").write_text("x = 1\n")
    mods = pack_runtime.module_closure(str(tmp_path), seeds=("a",))
    assert mods == {"a", "b", "missing_local"}
    with pytest.raises(pack_runtime.PackError):
        pack_runtime.module_closure(str(tmp_path), seeds=("a", "nonexistent"))


def test_collect_files_covers_runtime_and_skips_junk():
    files = pack_runtime.collect_files(HERE)
    names = {arc for _, arc in files}
    # launchers ship inside the zip
    assert "HDC_Det_runtime/run_demo.bat" in names
    assert "HDC_Det_runtime/run_demo.command" in names
    # env pinning so `uv sync --frozen` works in the extracted folder
    assert "HDC_Det_runtime/pyproject.toml" in names
    assert "HDC_Det_runtime/uv.lock" in names
    # runtime data
    assert "HDC_Det_runtime/bank.npz" in names
    assert "HDC_Det_runtime/renders/manifest.csv" in names
    assert "HDC_Det_runtime/console/Drone Detection Console.dc.html" in names
    # the module that was missing from the hand-rolled zip
    assert "HDC_Det_runtime/roi_zoom.py" in names
    # never ship junk, tests, or local envs
    assert not any(".DS_Store" in n for n in names)
    assert not any("__pycache__" in n for n in names)
    assert not any(n.startswith("HDC_Det_runtime/tests/") for n in names)
    assert not any(n.startswith("HDC_Det_runtime/.venv/") for n in names)
    assert not any(n.endswith(".mp4") or n.endswith(".zip") for n in names)


def test_build_zip_marks_command_executable(tmp_path):
    src = tmp_path / "run_demo.command"
    src.write_text("#!/bin/bash\necho ok\n")
    out = tmp_path / "out.zip"
    pack_runtime.build_zip(
        [(str(src), "HDC_Det_runtime/run_demo.command")], str(out))
    with zipfile.ZipFile(out) as zf:
        info = zf.getinfo("HDC_Det_runtime/run_demo.command")
        assert (info.external_attr >> 16) & 0o111    # exec bits survive
