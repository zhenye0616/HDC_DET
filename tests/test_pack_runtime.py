import base64
import csv
import hashlib
import io
import json
import os
import re
import zipfile

import numpy as np
import pytest
from PIL import Image

import pack_runtime
from hdc_det import bank_registry, paths


HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write_synthetic_manifest(root, manifest_rel, bank_rel, mask_relpaths):
    manifest = root / manifest_rel
    manifest.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "index", "memory_id", "family", "source_group", "mask_path",
        "yaw_deg", "pitch_deg", "roll_deg", "renders_dir", "bank_path",
        "aliases_json",
    )
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, mask_rel in enumerate(mask_relpaths):
            absolute_mask = str((root / mask_rel).resolve())
            alias = {
                "memory_id": f"alias:{index}",
                "mask_path": absolute_mask,
            }
            writer.writerow({
                "index": index,
                "memory_id": f"render:{index}",
                "family": "render",
                "source_group": "render:fixture",
                "mask_path": absolute_mask,
                "yaw_deg": index * 30,
                "pitch_deg": 0,
                "roll_deg": 0,
                "renders_dir": str((root / mask_rel).parent.resolve()),
                "bank_path": (
                    "/private/tmp/build/bank-candidate.npz"
                    if index == 0 else str((root / bank_rel).resolve())
                ),
                "aliases_json": json.dumps([alias]),
            })


@pytest.fixture
def runtime_fixture_root(tmp_path, monkeypatch):
    """A complete, tiny packer checkout with no ignored repo artifacts."""
    root = tmp_path / "checkout"

    package = root / "src" / "hdc_det"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "server.py").write_text(
        "from hdc_det import semantic_seed\n", encoding="utf-8")
    (package / "semantic_seed.py").write_text(
        "def seed(): return None\n", encoding="utf-8")

    for relative, content in (
        ("runtime/pyproject.toml", "[project]\nname='fixture'\n"),
        ("runtime/uv.lock", "version = 1\n"),
        ("docs/README_RUNTIME.md", "fixture runtime\n"),
        (".python-version", "3.12\n"),
        ("run_demo.bat", "@echo off\n"),
        ("data/video_rule.json", "{}\n"),
        ("data/banks/t72_v1.rule.json", "{}\n"),
        ("data/annotations/t72_v1.points.json", "{}\n"),
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    vendor = root / "console" / "assets" / "vendor"
    vendor.mkdir(parents=True)
    react = b"fixture react"
    react_dom = b"fixture react-dom"
    (vendor / "react-18.3.1.production.min.js").write_bytes(react)
    (vendor / "react-dom-18.3.1.production.min.js").write_bytes(react_dom)
    sri = lambda payload: base64.b64encode(  # noqa: E731 - compact fixture
        hashlib.sha384(payload).digest()).decode()
    (root / "console" / "support.js").write_text(
        'var REACT_URL = "/assets/vendor/'
        'react-18.3.1.production.min.js";\n'
        f'var REACT_SRI = "sha384-{sri(react)}";\n'
        'var REACT_DOM_URL = "/assets/vendor/'
        'react-dom-18.3.1.production.min.js";\n'
        f'var REACT_DOM_SRI = "sha384-{sri(react_dom)}";\n',
        encoding="utf-8",
    )
    (root / "console" / "Drone Detection Console.dc.html").write_text(
        "<!doctype html><title>fixture</title>\n", encoding="utf-8")

    default_masks = ["data/renders/a.png", "data/renders/b.png"]
    tank_masks = ["data/renders_t72/a.png", "data/renders_t72/b.png"]
    for index, relative in enumerate(default_masks + tank_masks):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pixels = np.zeros((18, 18), dtype=np.uint8)
        pixels[3 + index:12 + index, 4:14] = 255
        Image.fromarray(pixels, "L").save(path)

    default_bank = root / "data" / "bank.npz"
    default_bank.parent.mkdir(parents=True, exist_ok=True)
    np.savez(default_bank, poses=np.zeros((len(default_masks), 3), dtype=np.float32))
    tank_bank = root / "data" / "banks" / "t72_v1.npz"
    tank_bank.parent.mkdir(parents=True, exist_ok=True)
    np.savez(tank_bank, poses=np.zeros((len(tank_masks), 3), dtype=np.float32))
    _write_synthetic_manifest(
        root, pack_runtime.DEFAULT_BANK_MANIFEST, "data/bank.npz",
        default_masks)
    _write_synthetic_manifest(
        root, pack_runtime.TANK_BANK_MANIFEST, "data/banks/t72_v1.npz",
        tank_masks)

    monkeypatch.setattr(pack_runtime, "_vendored_sam2_files", lambda: [
        (
            pack_runtime.GeneratedFile(b"fixture sam2"),
            "HDC_Det_runtime/src/sam2/sam2_video_predictor.py",
        ),
        (
            pack_runtime.GeneratedFile(b"fixture license"),
            "HDC_Det_runtime/THIRD_PARTY_LICENSES/LICENSE",
        ),
    ])
    return str(root)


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


def test_collect_files_covers_runtime_and_skips_junk(runtime_fixture_root):
    files = pack_runtime.collect_files(runtime_fixture_root)
    names = {arc for _, arc in files}
    # one-click Windows launcher; no second platform/manual launcher
    assert "HDC_Det_runtime/run_demo.bat" in names
    assert "HDC_Det_runtime/run_demo.command" not in names
    # minimal env pins are renamed to the extracted root
    assert "HDC_Det_runtime/pyproject.toml" in names
    assert "HDC_Det_runtime/uv.lock" in names
    assert "HDC_Det_runtime/README.md" in names
    # runtime data and only the console assets referenced by the live UI
    assert "HDC_Det_runtime/data/bank.npz" in names
    assert "HDC_Det_runtime/data/bank.manifest.csv" in names
    assert "HDC_Det_runtime/data/video_rule.json" in names
    assert "HDC_Det_runtime/data/banks/t72_v1.npz" in names
    assert "HDC_Det_runtime/data/banks/t72_v1.manifest.csv" in names
    assert "HDC_Det_runtime/data/banks/t72_v1.rule.json" in names
    assert "HDC_Det_runtime/data/annotations/t72_v1.points.json" in names
    assert "HDC_Det_runtime/console/Drone Detection Console.dc.html" in names
    assert "HDC_Det_runtime/console/support.js" in names
    assert ("HDC_Det_runtime/console/assets/vendor/"
            "react-18.3.1.production.min.js") in names
    assert ("HDC_Det_runtime/console/assets/vendor/"
            "react-dom-18.3.1.production.min.js") in names
    # package modules land under src/hdc_det
    assert "HDC_Det_runtime/src/hdc_det/__init__.py" in names
    assert "HDC_Det_runtime/src/hdc_det/semantic_seed.py" in names
    # the locked SAM2 runtime is vendored, eliminating the Git prerequisite
    assert "HDC_Det_runtime/src/sam2/sam2_video_predictor.py" in names
    assert "HDC_Det_runtime/THIRD_PARTY_LICENSES/LICENSE" in names
    # Never ship junk, docs, footage, offline scripts, or full-resolution mask
    # corpora. Every retained memory is instead covered by a compact generated
    # silhouette at its relocatable data path.
    assert not any(".DS_Store" in n for n in names)
    assert not any("__pycache__" in n for n in names)
    assert not any(n.startswith("HDC_Det_runtime/tests/") for n in names)
    assert not any(n.startswith("HDC_Det_runtime/.venv/") for n in names)
    assert not any(n.startswith("HDC_Det_runtime/docs/") for n in names)
    assert not any(n.startswith("HDC_Det_runtime/footage/") for n in names)
    assert not any(n.startswith("HDC_Det_runtime/scripts/") for n in names)
    default_masks = pack_runtime._console_bank_mask_files(runtime_fixture_root)
    tank_masks = pack_runtime._console_bank_mask_files(
        runtime_fixture_root, pack_runtime.TANK_BANK_MANIFEST)
    assert default_masks and tank_masks
    assert all(isinstance(payload, pack_runtime.GeneratedFile)
               for payload, _ in default_masks + tank_masks)
    assert {archive for _, archive in default_masks + tank_masks} <= names
    unique_generated = {
        archive: payload
        for payload, archive in default_masks + tank_masks
    }
    assert sum(len(payload.content)
               for payload in unique_generated.values()) < 12_000_000
    assert not any(n.startswith("HDC_Det_runtime/console/assets/scenes/")
                   for n in names)
    assert not any(n.startswith("HDC_Det_runtime/console/assets/explain/")
                   for n in names)
    assert "HDC_Det_runtime/console/README_demo.md" not in names
    assert "HDC_Det_runtime/console/make_assets.py" not in names
    assert not any(n.endswith(".mp4") or n.endswith(".zip") for n in names)
    assert not any(n.lower().endswith(pack_runtime.MODEL_WEIGHT_SUFFIXES)
                   for n in names)
    assert sum(pack_runtime._payload_size(source) for source, _ in files) \
        <= pack_runtime.MAX_RUNTIME_UNCOMPRESSED_BYTES
    assert all(pack_runtime._payload_size(source)
               <= pack_runtime.MAX_RUNTIME_MEMBER_BYTES
               for source, _ in files)


def test_split_profiles_are_disjoint_and_recreate_full_runtime(
        tmp_path, runtime_fixture_root):
    code_files = pack_runtime.collect_code_files(runtime_fixture_root)
    bank_files = pack_runtime.collect_bank_files(runtime_fixture_root)
    full_files = pack_runtime.collect_files(runtime_fixture_root)
    code_names = {archive for _, archive in code_files}
    bank_names = {archive for _, archive in bank_files}
    full_names = {archive for _, archive in full_files}

    assert code_names.isdisjoint(bank_names)
    assert code_names | bank_names == full_names
    assert code_names
    assert bank_names
    assert not any(name.startswith("HDC_Det_runtime/data/")
                   for name in code_names)
    assert all(name.startswith("HDC_Det_runtime/data/")
               for name in bank_names)
    assert "HDC_Det_runtime/run_demo.bat" in code_names
    assert "HDC_Det_runtime/data/bank.npz" in bank_names
    assert "HDC_Det_runtime/data/banks/t72_v1.npz" in bank_names
    assert "HDC_Det_runtime/data/annotations/t72_v1.points.json" in bank_names

    code_zip = tmp_path / "code.zip"
    pack_runtime.build_zip(
        code_files,
        code_zip,
        max_archive_bytes=pack_runtime.MAX_CODE_ARCHIVE_BYTES,
    )
    assert code_zip.stat().st_size < pack_runtime.MAX_CODE_ARCHIVE_BYTES
    with zipfile.ZipFile(code_zip) as archive:
        assert archive.testzip() is None
        assert not any(name.startswith("HDC_Det_runtime/data/")
                       for name in archive.namelist())


def test_packer_fails_closed_on_weights_and_size_regressions(
        tmp_path, monkeypatch):
    with pytest.raises(pack_runtime.PackError, match="weight/checkpoint"):
        pack_runtime.build_zip(
            [(pack_runtime.GeneratedFile(b"weight"),
              "HDC_Det_runtime/model.safetensors")],
            tmp_path / "weight.zip",
        )

    monkeypatch.setattr(pack_runtime, "MAX_RUNTIME_MEMBER_BYTES", 3)
    with pytest.raises(pack_runtime.PackError, match="member exceeds"):
        pack_runtime.build_zip(
            [(pack_runtime.GeneratedFile(b"1234"),
              "HDC_Det_runtime/data/too-large.npz")],
            tmp_path / "large.zip",
        )


def test_build_zip_is_atomic_on_post_write_validation_failure(tmp_path):
    output = tmp_path / "runtime.zip"
    output.write_bytes(b"previous validated artifact")
    before = output.read_bytes()

    with pytest.raises(pack_runtime.PackError, match="archive exceeds"):
        pack_runtime.build_zip(
            [(pack_runtime.GeneratedFile(b"payload"),
              "HDC_Det_runtime/data/payload.txt")],
            output,
            max_archive_bytes=1,
        )

    assert output.read_bytes() == before
    assert not (tmp_path / "runtime.zip.sha256").exists()
    assert not list(tmp_path.glob(".runtime.zip.*.tmp"))


def test_build_zip_emits_integrity_manifest_hash_and_safe_overwrite(tmp_path):
    output = tmp_path / "runtime.zip"
    files = [
        (pack_runtime.GeneratedFile(b"beta"),
         "HDC_Det_runtime/data/b.txt"),
        (pack_runtime.GeneratedFile(b"alpha"),
         "HDC_Det_runtime/data/a.txt"),
    ]
    result = pack_runtime.build_zip(files, output, profile="code")
    original = output.read_bytes()

    assert result.sha256 == hashlib.sha256(original).hexdigest()
    assert result.size == len(original)
    assert result.reused is False
    assert (tmp_path / "runtime.zip.sha256").read_text() == (
        f"{result.sha256}  runtime.zip\n")
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert result.release_manifest in archive.namelist()
        release = json.loads(archive.read(result.release_manifest))
        assert release["schema_version"] == pack_runtime.RELEASE_MANIFEST_SCHEMA
        assert release["profile"] == "code"
        assert release["payload_contents_sha256"] == result.contents_sha256
        assert release["payload_member_count"] == 2
        records = {row["path"]: row for row in release["payload_members"]}
        assert records["HDC_Det_runtime/data/a.txt"] == {
            "path": "HDC_Det_runtime/data/a.txt",
            "bytes": 5,
            "sha256": hashlib.sha256(b"alpha").hexdigest(),
        }

    # Same inputs are byte-for-byte reproducible and safely reuse the output.
    repeated = pack_runtime.build_zip(files, output, profile="code")
    assert repeated.reused is True
    assert output.read_bytes() == original
    assert repeated.sha256 == result.sha256

    changed = [
        (pack_runtime.GeneratedFile(b"changed"),
         "HDC_Det_runtime/data/a.txt"),
    ]
    with pytest.raises(pack_runtime.PackError, match="refusing to overwrite"):
        pack_runtime.build_zip(changed, output, profile="code")
    assert output.read_bytes() == original

    replaced = pack_runtime.build_zip(
        changed, output, profile="code", overwrite=True)
    assert replaced.sha256 != result.sha256
    assert hashlib.sha256(output.read_bytes()).hexdigest() == replaced.sha256


@pytest.mark.parametrize("manifest_rel", pack_runtime.BANK_MANIFESTS)
def test_packaged_bank_manifests_have_only_relocatable_paths(
        tmp_path, runtime_fixture_root, manifest_rel):
    files = pack_runtime.collect_bank_files(runtime_fixture_root)
    package = tmp_path / "banks.zip"
    pack_runtime.build_zip(files, package, profile="banks")
    archive_name = f"{pack_runtime.PREFIX}/{manifest_rel}"

    with zipfile.ZipFile(package) as archive:
        packaged = archive.read(archive_name).decode("utf-8")
        member_names = set(archive.namelist())
    assert runtime_fixture_root not in packaged
    assert "/private/" not in packaged
    reader = csv.DictReader(io.StringIO(packaged))
    for row in reader:
        assert row["mask_path"].startswith("data/")
        assert f"{pack_runtime.PREFIX}/{row['mask_path']}" in member_names
        assert not pack_runtime._is_absolute_recorded_path(row["renders_dir"])
        assert not pack_runtime._is_absolute_recorded_path(row["bank_path"])
        for alias in json.loads(row["aliases_json"]):
            assert alias["mask_path"].startswith("data/")
            assert not pack_runtime._is_absolute_recorded_path(
                alias["mask_path"])


def test_console_react_boot_dependencies_are_local_and_integrity_pinned():
    support_path = os.path.join(HERE, "console", "support.js")
    support = open(support_path, encoding="utf-8").read()
    pairs = (
        ("REACT_URL", "REACT_SRI"),
        ("REACT_DOM_URL", "REACT_DOM_SRI"),
    )
    for url_name, sri_name in pairs:
        url = re.search(rf'var {url_name} = "([^"]+)";', support).group(1)
        sri = re.search(rf'var {sri_name} = "sha384-([^"]+)";', support).group(1)
        assert url.startswith("/assets/vendor/")
        asset = os.path.join(
            HERE, "console", "assets", url.removeprefix("/assets/"))
        digest = base64.b64encode(hashlib.sha384(open(asset, "rb").read()).digest())
        assert digest.decode() == sri
    assert "https://unpkg.com/react@" not in support
    assert "https://unpkg.com/react-dom@" not in support

    # Babel remains a lazy optional x-import helper in generated support.js;
    # this console has no x-import, so it is not part of the boot path.
    html = open(
        os.path.join(HERE, "console", "Drone Detection Console.dc.html"),
        encoding="utf-8",
    ).read()
    assert "<x-import" not in html


@pytest.mark.parametrize("manifest_rel", [
    pack_runtime.DEFAULT_BANK_MANIFEST,
    pack_runtime.TANK_BANK_MANIFEST,
])
def test_compact_packaged_masks_cover_every_retained_memory(
        runtime_fixture_root, manifest_rel):
    entries = {
        archive: payload
        for payload, archive in pack_runtime._console_bank_mask_files(
            runtime_fixture_root, manifest_rel)
    }
    rows = pack_runtime._bank_manifest_rows(runtime_fixture_root, manifest_rel)
    requested = set()
    for row in rows:
        source = pack_runtime._manifest_source_path(
            runtime_fixture_root, row["mask_path"])
        requested.add(os.path.join(
            pack_runtime.PREFIX,
            os.path.relpath(source, os.path.abspath(runtime_fixture_root)),
        ))

    assert requested == set(entries)
    assert all(payload.content.startswith(b"\x89PNG\r\n\x1a\n")
               for payload in entries.values())


def _repository_artifact_gap():
    required = [source for source, _ in pack_runtime.BANK_STATIC_FILES]
    required.extend(pack_runtime.BANK_MANIFESTS)
    for relative in required:
        if not os.path.isfile(os.path.join(HERE, relative)):
            return f"missing {relative}"
    for manifest in pack_runtime.BANK_MANIFESTS:
        try:
            rows = pack_runtime._bank_manifest_rows(HERE, manifest)
            for row in rows:
                pack_runtime._manifest_source_path(HERE, row["mask_path"])
        except pack_runtime.PackError as exc:
            return str(exc)
    return ""


def test_repository_runtime_artifacts_pass_full_collection_when_available():
    """Integration coverage for the ignored banks/source-mask corpus."""
    gap = _repository_artifact_gap()
    if gap:
        pytest.skip(f"artifact-backed packaging integration unavailable: {gap}")

    files = pack_runtime.collect_files(HERE)
    names = {name for _, name in files}
    assert f"{pack_runtime.PREFIX}/data/bank.npz" in names
    assert f"{pack_runtime.PREFIX}/data/banks/t72_v1.npz" in names
    for manifest in pack_runtime.BANK_MANIFESTS:
        archive_name = f"{pack_runtime.PREFIX}/{manifest}"
        payload = next(source for source, name in files
                       if name == archive_name)
        assert isinstance(payload, pack_runtime.GeneratedFile)
        assert b"/Users/" not in payload.content
        assert b"/private/" not in payload.content


@pytest.mark.parametrize("indices", ([0, 2], [0, 1, 2, 3]))
def test_packer_rejects_manifest_that_cannot_map_every_bank_winner(
        tmp_path, indices):
    data = tmp_path / "data"
    data.mkdir()
    bank = data / "example.npz"
    np.savez(bank, poses=np.zeros((3, 3), dtype=np.float32))
    mask = data / "mask.png"
    Image.fromarray(np.full((16, 16), 255, dtype=np.uint8), "L").save(mask)
    manifest = data / "example.manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("index", "family", "mask_path"))
        writer.writeheader()
        for index in indices:
            writer.writerow({
                "index": index,
                "family": "render",
                "mask_path": str(mask),
            })

    with pytest.raises(pack_runtime.PackError,
                       match="does not cover bank memories"):
        pack_runtime._console_bank_mask_files(
            str(tmp_path), os.path.join("data", "example.manifest.csv"))


def _raw_rows_for_indices(root, manifest_rel, indices):
    path = os.path.join(root, manifest_rel)
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        selected = {}
        for row in reader:
            try:
                index = int(row.get("index", ""))
            except ValueError:
                continue
            if index in indices and index not in selected:
                selected[index] = row
    return fields, [selected[index] for index in indices]


@pytest.mark.parametrize(("manifest_rel", "bank_rel", "bank_id"), [
    (pack_runtime.DEFAULT_BANK_MANIFEST, "data/bank.npz", "shahed136"),
    (pack_runtime.TANK_BANK_MANIFEST, "data/banks/t72_v1.npz", "t72_v1"),
])
def test_packaged_exact_memory_and_pose_endpoints_cover_arbitrary_rows(
        tmp_path, monkeypatch, runtime_fixture_root,
        manifest_rel, bank_rel, bank_id):
    """First/middle/last winners remain viewable after source masks are gone."""
    rows = pack_runtime._bank_manifest_rows(runtime_fixture_root, manifest_rel)
    exact_rows = [rows[0], rows[len(rows) // 2], rows[-1]]
    render_row = next(row for row in rows if row["family"] == "render")
    selected = {row["index"]: row for row in exact_rows + [render_row]}
    entries = dict((archive, payload)
                   for payload, archive in
                   pack_runtime._console_bank_mask_files(
                       runtime_fixture_root, manifest_rel))

    selected_entries = []
    relocated_by_index = {}
    for index, row in selected.items():
        source = pack_runtime._manifest_source_path(
            runtime_fixture_root, row["mask_path"])
        relative = os.path.relpath(
            source, os.path.abspath(runtime_fixture_root))
        archive = os.path.join(pack_runtime.PREFIX, relative)
        selected_entries.append((entries[archive], archive))
        relocated_by_index[index] = f"/retired/build/HDC_Det/{relative}"

    package = tmp_path / "runtime.zip"
    pack_runtime.build_zip(selected_entries, package)
    with zipfile.ZipFile(package) as zf:
        zf.extractall(tmp_path)
    runtime_root = tmp_path / pack_runtime.PREFIX
    packaged_bank = runtime_root / bank_rel
    packaged_bank.parent.mkdir(parents=True, exist_ok=True)
    np.savez(packaged_bank, poses=np.zeros((len(selected), 3), dtype=np.float32))

    indices = list(selected)
    fields, raw_rows = _raw_rows_for_indices(
        runtime_fixture_root, manifest_rel, set(indices))
    for raw in raw_rows:
        raw["mask_path"] = relocated_by_index[int(raw["index"])]
    packaged_manifest = packaged_bank.with_suffix(".manifest.csv")
    with packaged_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(raw_rows)

    monkeypatch.setenv("HDC_DET_LIGHT_IMPORT", "1")
    from fastapi.testclient import TestClient
    from hdc_det import server

    monkeypatch.setattr(paths, "ROOT", str(runtime_root))
    if bank_id == "shahed136":
        monkeypatch.setattr(paths, "DEFAULT_BANK_PATH", str(packaged_bank))
        monkeypatch.setattr(paths, "BANKS_DIR", str(runtime_root / "data/banks"))
    else:
        monkeypatch.setattr(
            paths, "DEFAULT_BANK_PATH", str(runtime_root / "data/missing.npz"))
        monkeypatch.setattr(paths, "BANKS_DIR", str(packaged_bank.parent))
    monkeypatch.setattr(server, "ACTIVE_BANK_PATH", str(packaged_bank))
    preset_paths = dict(server.TARGET_PRESET_BANK_PATHS)
    preset_paths["drone" if bank_id == "shahed136" else "tank"] = str(
        packaged_bank)
    monkeypatch.setattr(server, "TARGET_PRESET_BANK_PATHS", preset_paths)
    bank_registry._manifest_cache.clear()
    client = TestClient(server.app)

    for row in exact_rows:
        response = client.get(
            f"/api/bank/memories/{row['index']}.png?bank={bank_id}")
        assert response.status_code == 200, response.text
        image = Image.open(io.BytesIO(response.content))
        assert image.format == "PNG"
        assert image.getchannel("A").getextrema()[1] > 0

    # Prove the response came from the extracted package rather than an
    # accidentally reachable build-checkout path.
    last_source = pack_runtime._manifest_source_path(
        runtime_fixture_root, exact_rows[-1]["mask_path"])
    packaged_last = runtime_root / os.path.relpath(
        last_source, os.path.abspath(runtime_fixture_root))
    packaged_last.unlink()
    response = client.get(
        f"/api/bank/memories/{exact_rows[-1]['index']}.png?bank={bank_id}")
    assert response.status_code == 404

    yaw, pitch, roll = render_row["pose"]
    response = client.get(
        "/api/bank/pose_thumb.png",
        params={"bank": bank_id, "yaw": yaw, "pitch": pitch, "roll": roll},
    )
    assert response.status_code == 200, response.text
    assert Image.open(io.BytesIO(response.content)).format == "PNG"


def test_windows_launcher_has_no_manual_python_or_git_prerequisite():
    launcher = open(os.path.join(HERE, "run_demo.bat")).read()
    assert "UV_UNMANAGED_INSTALL" in launcher
    assert "sync --frozen --no-dev --python 3.12" in launcher
    assert "hf_hub_download" in launcher
    assert "snapshot_download" in launcher
    assert "google/owlv2-base-patch16-ensemble" in launcher
    assert "cfd3195ba4ea9592eec887ded089f4c08eff231d" in launcher
    assert "HF_HOME=%HDC_RUNTIME_HOME%\\huggingface" in launcher
    assert "LOCALAPPDATA" in launcher
    assert "PYTHONPATH" in launcher
    assert 'set "HDC_PART_POINTS=1"' in launcher
    assert "HDC_PART_STRICT_POSE" not in launcher
    assert "HDC_Det_runtime_banks_*.zip" in launcher
    assert "%CD%\\data\\bank.npz" in launcher
    assert "%CD%\\data\\banks\\t72_v1.npz" in launcher
    assert "%CD%\\data\\annotations\\t72_v1.points.json" in launcher
    assert launcher.index("data\\bank.npz") < launcher.index("UV_EXE%\" sync")
    assert "where git" not in launcher.lower()
    assert "install it manually" not in launcher.lower()


def test_runtime_manifest_excludes_development_and_git_dependencies():
    manifest = open(os.path.join(HERE, "runtime", "pyproject.toml")).read()
    assert "package = false" in manifest
    assert "SAM-2" not in manifest
    assert "git+" not in manifest
    assert "matplotlib" not in manifest
    assert "mcos-decoder" not in manifest
    assert '"scipy' not in manifest
    # OWLv2 uses torchvision's compact image backend. Without torchvision,
    # Transformers falls back to a PIL processor that requires SciPy.
    assert '"torchvision>=0.20.1,<1"' in manifest
    assert '"transformers==5.12.1"' in manifest
