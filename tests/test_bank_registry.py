"""bank_registry: manifest-driven bank discovery and memory visuals."""
import csv
import io
import os

import numpy as np
import pytest
from PIL import Image

from hdc_det import bank_registry, paths

MANIFEST_FIELDS = ["index", "memory_id", "family", "source_group",
                   "mask_path", "yaw_deg", "pitch_deg", "roll_deg", "pose"]


def _write_mask(path, kind="L"):
    m = np.zeros((32, 48), dtype=np.uint8)
    m[10:22, 8:40] = 255
    if kind == "RGBA":
        rgba = np.zeros((32, 48, 4), dtype=np.uint8)
        rgba[..., :3] = 255
        rgba[..., 3] = m
        Image.fromarray(rgba, "RGBA").save(path)
    else:
        Image.fromarray(m, "L").save(path)


def _bank_fixture(tmp_path, name="boat_v0", rows=None):
    bank = tmp_path / f"{name}.npz"
    np.savez(bank, poses=np.zeros((3, 3), dtype=np.float32))
    manifest = tmp_path / f"{name}.manifest.csv"
    if rows is None:
        rows = []
        for i in range(3):
            mask = tmp_path / f"{name}_m{i}.png"
            _write_mask(mask)
            rows.append({"index": i, "memory_id": f"real:x:{i}",
                         "family": "real", "source_group": "x",
                         "mask_path": str(mask), "yaw_deg": "0.0",
                         "pitch_deg": "0.0", "roll_deg": "0.0", "pose": ""})
    with manifest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    bank_registry._manifest_cache.clear()
    return str(bank)


def test_load_manifest_drops_alias_rows(tmp_path):
    mask = tmp_path / "m.png"
    _write_mask(mask)
    row = {"index": 0, "memory_id": "a", "family": "render",
           "source_group": "g", "mask_path": str(mask), "yaw_deg": "45.0",
           "pitch_deg": "30.0", "roll_deg": "0.0", "pose": ""}
    alias = dict(row, memory_id="a-alias")
    bank = _bank_fixture(tmp_path, rows=[row, alias])
    rows = bank_registry.load_manifest(bank)
    assert len(rows) == 1
    assert rows[0]["pose"] == [45.0, 30.0, 0.0]


def test_load_manifest_survives_oversized_alias_field(tmp_path):
    # Dedupe-pruned sweeps serialize alias lists as one JSON field that can
    # exceed csv's 128 KiB default limit (t72_v1 regression: the console's
    # whole bank list 500'd on it).
    mask = tmp_path / "m.png"
    _write_mask(mask)
    row = {"index": 0, "memory_id": "a", "family": "render",
           "source_group": "g", "mask_path": str(mask), "yaw_deg": "0.0",
           "pitch_deg": "0.0", "roll_deg": "0.0",
           "pose": "x" * (256 * 1024)}
    bank = _bank_fixture(tmp_path, rows=[row])
    rows = bank_registry.load_manifest(bank)
    assert len(rows) == 1


def test_bank_summary_families_and_pose_sweep(tmp_path):
    bank = _bank_fixture(tmp_path)
    s = bank_registry.bank_summary(bank, active=True)
    assert s["views"] == 3
    assert s["families"] == {"real": 3}
    assert s["has_pose_sweep"] is False
    assert s["active"] is True
    assert s["name"] == "Boat V0"


def test_bank_summary_without_manifest_reads_npz(tmp_path):
    bank = tmp_path / "solo.npz"
    np.savez(bank, poses=np.zeros((7, 3), dtype=np.float32))
    s = bank_registry.bank_summary(str(bank), active=False)
    assert s["views"] == 7
    assert s["has_manifest"] is False


def test_list_banks_marks_active(tmp_path, monkeypatch):
    banks_dir = tmp_path / "banks"
    banks_dir.mkdir()
    bank = _bank_fixture(banks_dir)
    monkeypatch.setattr(paths, "DEFAULT_BANK_PATH",
                        str(tmp_path / "missing-default.npz"))
    monkeypatch.setattr(paths, "BANKS_DIR", str(banks_dir))
    listed = bank_registry.list_banks(bank)
    assert [b["id"] for b in listed] == ["boat_v0"]
    assert listed[0]["active"] is True


def test_silhouette_thumb_png_handles_l_and_rgba(tmp_path):
    for kind in ("L", "RGBA"):
        p = tmp_path / f"m_{kind}.png"
        _write_mask(p, kind)
        png = bank_registry.silhouette_thumb_png(str(p))
        im = Image.open(io.BytesIO(png))
        assert im.mode == "RGBA"
        assert np.asarray(im.getchannel("A")).max() > 0
    assert bank_registry.silhouette_thumb_png(str(tmp_path / "no.png")) is None


@pytest.mark.parametrize("recorded", [
    "/original/build/HDC_Det/data/renders/m.png",
    r"C:\original\build\HDC_Det\data\renders\m.png",
    "data/renders/m.png",
])
def test_packaged_mask_path_rebases_below_runtime_root(
        tmp_path, monkeypatch, recorded):
    runtime_root = tmp_path / "runtime"
    mask = runtime_root / "data" / "renders" / "m.png"
    mask.parent.mkdir(parents=True)
    _write_mask(mask)
    monkeypatch.setattr(paths, "ROOT", str(runtime_root))

    assert bank_registry.resolve_mask_path(recorded) == str(mask)
    assert bank_registry.silhouette_thumb_png(recorded) is not None


def test_packaged_mask_rebase_cannot_escape_runtime_root(tmp_path, monkeypatch):
    outside = tmp_path / "outside.png"
    _write_mask(outside)
    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()
    monkeypatch.setattr(paths, "ROOT", str(runtime_root))
    recorded = "data/../outside.png"
    assert bank_registry.resolve_mask_path(recorded) == recorded


def test_nearest_render_row_circular_yaw(tmp_path):
    mask = tmp_path / "m.png"
    _write_mask(mask)
    rows = [{"index": i, "memory_id": f"r{i}", "family": "render",
             "source_group": "g", "mask_path": str(mask),
             "yaw_deg": str(float(y)), "pitch_deg": "0.0",
             "roll_deg": "0.0", "pose": ""} for i, y in enumerate([10, 350])]
    bank = _bank_fixture(tmp_path, rows=rows)
    assert bank_registry.nearest_render_row(bank, 355, 0)["index"] == 1
    assert bank_registry.nearest_render_row(bank, 15, 0)["index"] == 0


def test_nearest_render_row_none_for_real_only(tmp_path):
    bank = _bank_fixture(tmp_path)
    assert bank_registry.nearest_render_row(bank, 0, 0) is None


def test_sample_memories_stratifies(tmp_path):
    mask = tmp_path / "m.png"
    _write_mask(mask)
    rows = []
    for i in range(20):
        rows.append({"index": i, "memory_id": f"r{i}",
                     "family": "render" if i < 10 else "real",
                     "source_group": "g", "mask_path": str(mask),
                     "yaw_deg": "0.0", "pitch_deg": "0.0", "roll_deg": "0.0",
                     "pose": ""})
    bank = _bank_fixture(tmp_path, rows=rows)
    sampled = bank_registry.sample_memories(bank, 6)
    fams = {r["family"] for r in sampled}
    assert fams == {"render", "real"}
    assert len(sampled) <= 6


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("HDC_DET_LIGHT_IMPORT", "1")
    from fastapi.testclient import TestClient
    from hdc_det import server
    bank = _bank_fixture(tmp_path)
    monkeypatch.setattr(server, "ACTIVE_BANK_PATH", bank)
    monkeypatch.setattr(server, "ENABLE_DEV_BANK_API", True)
    return TestClient(server.app), server, bank


def test_api_banks_and_memory_thumbs(client, monkeypatch, tmp_path):
    tc, server, bank = client
    monkeypatch.setattr(paths, "DEFAULT_BANK_PATH",
                        str(tmp_path / "missing-default.npz"))
    monkeypatch.setattr(paths, "BANKS_DIR", str(tmp_path / "nobanks"))
    r = tc.get("/api/banks")
    assert r.status_code == 200
    assert r.json()["banks"][0]["id"] == "boat_v0"

    r = tc.get("/api/bank/memories?limit=2")
    assert r.status_code == 200
    mems = r.json()["memories"]
    assert mems and mems[0]["thumb"].endswith(".png?bank=boat_v0")

    r = tc.get(mems[0]["thumb"])
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.headers["cache-control"] == "no-store"

    pose_mask = bank_registry.load_manifest(bank)[0]["mask_path"]
    monkeypatch.setattr(
        bank_registry,
        "nearest_render_row",
        lambda *_args, **_kwargs: {"mask_path": pose_mask},
    )
    pose = tc.get("/api/bank/pose_thumb.png?yaw=15&pitch=-30&roll=60")
    assert pose.status_code == 200
    assert pose.headers["cache-control"] == "no-store"

    assert tc.get("/api/bank/memories/999.png").status_code == 404


def test_api_activate_refuses_while_jobs_active(client, monkeypatch):
    tc, server, bank = client
    monkeypatch.setitem(server.JOBS, "j1", {"status": "running"})
    r = tc.post("/api/banks/activate", data={"bank": bank})
    assert r.status_code == 409


def test_api_activate_swaps_globals(client, monkeypatch):
    tc, server, bank = client
    sentinel = ("BANK2", "RULE2", {"runtime_ready": False})
    monkeypatch.setattr(server, "_load_bank_runtime", lambda p: sentinel)
    monkeypatch.setattr(server, "JOBS", {})
    r = tc.post("/api/banks/activate", data={"bank": bank})
    assert r.status_code == 200
    assert server.BANK == "BANK2"
    assert server.ACTIVE_BANK_PATH == bank
    assert r.json()["bank"]["id"] == "boat_v0"

    assert tc.post("/api/banks/activate",
                   data={"bank": "/nope/missing.npz"}).status_code == 404
