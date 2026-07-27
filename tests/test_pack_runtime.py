import os

import pytest

import pack_runtime


HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_module_closure_includes_lazy_imports():
    # The closure must walk function-level imports too (a 2026-07-01 zip shipped
    # without a module whose import happened inside a function body).
    mods = pack_runtime.module_closure(HERE)
    assert "paths" in mods        # data-path resolution ships with the zip


def test_module_closure_walks_package_imports(tmp_path):
    pkg = tmp_path / "src" / "hdc_det"
    pkg.mkdir(parents=True)
    (pkg / "a.py").write_text("from hdc_det import b\n")
    (pkg / "b.py").write_text(
        "import numpy\n"
        "def f():\n    from hdc_det.c import x\n")
    (pkg / "c.py").write_text("x = 1\n")
    mods = pack_runtime.module_closure(
        str(tmp_path), seed_files=(os.path.join("src", "hdc_det", "a.py"),))
    assert mods == {"a", "b", "c"}
    with pytest.raises(pack_runtime.PackError):
        pack_runtime.module_closure(
            str(tmp_path),
            seed_files=(os.path.join("src", "hdc_det", "missing.py"),))


def test_collect_files_covers_runtime_and_skips_junk():
    files = pack_runtime.collect_files(HERE)
    names = {arc for _, arc in files}
    # one-click Windows launcher; no second platform/manual launcher
    assert "HDC_Det_runtime/run_demo.bat" in names
    assert "HDC_Det_runtime/run_demo.command" not in names
    # minimal env pins are renamed to the extracted root
    assert "HDC_Det_runtime/pyproject.toml" in names
    assert "HDC_Det_runtime/uv.lock" in names
    # runtime data and only the console assets referenced by the live UI
    assert "HDC_Det_runtime/data/bank.npz" in names
    assert "HDC_Det_runtime/data/video_rule.json" in names
    assert "HDC_Det_runtime/console/Drone Detection Console.dc.html" in names
    assert "HDC_Det_runtime/console/support.js" in names
    assert "HDC_Det_runtime/console/assets/sil/r_y000_p000.png" in names
    # package modules land under src/hdc_det
    assert "HDC_Det_runtime/src/hdc_det/__init__.py" in names
    # the locked SAM2 runtime is vendored, eliminating the Git prerequisite
    assert "HDC_Det_runtime/src/sam2/sam2_video_predictor.py" in names
    assert "HDC_Det_runtime/THIRD_PARTY_LICENSES/LICENSE" in names
    # never ship junk, docs, footage, offline scripts, or source renders
    assert not any(".DS_Store" in n for n in names)
    assert not any("__pycache__" in n for n in names)
    assert not any(n.startswith("HDC_Det_runtime/tests/") for n in names)
    assert not any(n.startswith("HDC_Det_runtime/.venv/") for n in names)
    assert not any(n.startswith("HDC_Det_runtime/docs/") for n in names)
    assert not any(n.startswith("HDC_Det_runtime/footage/") for n in names)
    assert not any(n.startswith("HDC_Det_runtime/scripts/") for n in names)
    assert not any(n.startswith("HDC_Det_runtime/data/renders/") for n in names)
    assert not any(n.startswith("HDC_Det_runtime/console/assets/scenes/")
                   for n in names)
    assert not any(n.startswith("HDC_Det_runtime/console/assets/explain/")
                   for n in names)
    assert "HDC_Det_runtime/console/README_demo.md" not in names
    assert "HDC_Det_runtime/console/make_assets.py" not in names
    assert not any(n.endswith(".mp4") or n.endswith(".zip") for n in names)


def test_windows_launcher_has_no_manual_python_or_git_prerequisite():
    launcher = open(os.path.join(HERE, "run_demo.bat")).read()
    assert "UV_UNMANAGED_INSTALL" in launcher
    assert "sync --frozen --no-dev --python 3.12" in launcher
    assert "hf_hub_download" in launcher
    assert "PYTHONPATH" in launcher
    assert "where git" not in launcher.lower()
    assert "install it manually" not in launcher.lower()


def test_runtime_manifest_excludes_development_and_git_dependencies():
    manifest = open(os.path.join(HERE, "runtime", "pyproject.toml")).read()
    assert "package = false" in manifest
    assert "SAM-2" not in manifest
    assert "git+" not in manifest
    assert "matplotlib" not in manifest
    assert "mcos-decoder" not in manifest
