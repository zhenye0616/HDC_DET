import importlib
import json
import os
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def srv(monkeypatch, tmp_path):
    monkeypatch.setenv("HDC_DET_LIGHT_IMPORT", "1")
    monkeypatch.setenv("HDC_DET_VIDEO_ROOT", str(tmp_path))
    sys.modules.pop("server", None)
    server = importlib.import_module("server")
    with server.JOBS_LOCK:
        server.JOBS.clear()
    server.VIDEO_ROOT = str(tmp_path)
    server.MAX_RETAINED_JOBS = 10
    server.MAX_QUEUED_JOBS = 4
    return server


class Track:
    id = 1
    center = (5, 6)
    bbox = (2, 3, 4, 5)
    state = "confirmed"
    evidence = 3
    hits = 4
    score_best = 0.9
    verdict_best = "MATCH_STRICT"


def _job(tmp_path, job_id="abc12345"):
    job_dir = tmp_path / job_id
    job_dir.mkdir()
    return {
        "job_id": job_id,
        "status": "queued",
        "created": 1.0,
        "source": {"type": "frames_dir", "path": str(tmp_path)},
        "processed_frames": 0,
        "total_frames": None,
        "width": None,
        "height": None,
        "mode": "sam2",
        "sam": {"backend": "sam2", "sam_every": 1, "roi_expand": 0.40},
        "params": {
            "fps": None,
            "max_long_side": 1024,
            "sam_every": 1,
            "roi_expand": 0.40,
            "max_frames": None,
            "start": None,
            "end": None,
        },
        "dir": str(job_dir),
        "upload_path": None,
    }


def test_run_video_job_state_machine_done(monkeypatch, tmp_path, srv):
    job = _job(tmp_path)
    srv.JOBS[job["job_id"]] = job
    monkeypatch.setattr(srv, "_estimate_total", lambda job: 1)
    monkeypatch.setattr(srv, "_job_frames",
                        lambda job: [(0, np.zeros((12, 16, 3), dtype=np.uint8))])
    monkeypatch.setattr(srv, "build_motion_guided_sam2",
                        lambda **kwargs: object())

    def fake_process(frames, gen, bank, on_frame=None, generate_lock=None,
                     **kwargs):
        on_frame(0, np.zeros((12, 16, 3), dtype=np.uint8), [], [], [Track()],
                 {1: [[5, 6]]})

    monkeypatch.setattr(srv, "process_sequence", fake_process)
    srv._run_video_job(job["job_id"])

    assert srv.JOBS[job["job_id"]]["status"] == "done"
    assert srv.JOBS[job["job_id"]]["processed_frames"] == 1
    assert os.path.exists(tmp_path / job["job_id"] / "run.json")
    assert os.path.exists(tmp_path / job["job_id"] / "frames" / "0000.png")
    run = json.load(open(tmp_path / job["job_id"] / "run.json"))
    assert "motion_debug" in run["frames"][0]
    assert set(run["frames"][0]["motion_debug"]) >= {
        "raw_boxes", "boxes", "rois", "tracks", "stabilized", "threshold"
    }


def test_run_video_job_sam2_uses_motion_guided_segmenter(monkeypatch, tmp_path, srv):
    job = _job(tmp_path)
    srv.JOBS[job["job_id"]] = job
    monkeypatch.setattr(srv, "_estimate_total", lambda job: 1)
    monkeypatch.setattr(
        srv, "_job_frames",
        lambda job: [(0, np.zeros((24, 32, 3), dtype=np.uint8))])

    class FakeMotion:
        def __init__(self, **_kwargs):
            self.last = {
                "raw_boxes": [], "boxes": [], "rois": [], "tracks": [],
                "stabilized": False, "threshold": 18.0,
            }

        def update(self, frame):
            self.last = {
                "raw_boxes": [[4, 5, 4, 4]],
                "boxes": [[4, 5, 4, 4]],
                "rois": [[2, 3, 12, 12]],
                "tracks": [],
                "stabilized": False,
                "threshold": 18.0,
            }
            return [(2, 3, 12, 12)]

    class FakeSAM2:
        def __init__(self):
            self.calls = []

        def generate_from_rois(self, frame, rois):
            self.calls.append([tuple(r) for r in rois])
            mask = np.zeros(frame.shape[:2], dtype=bool)
            mask[3:15, 2:14] = True
            return [{"segmentation": mask, "bbox": [2, 3, 12, 12], "area": 144}]

    class FakeBank:
        def query(self, mask):
            return 0.74, "MATCH_STRICT", (0, -90, 30)

    fake_sam2 = FakeSAM2()
    monkeypatch.setattr(srv, "MotionROITracker", FakeMotion)
    monkeypatch.setattr(srv, "build_motion_guided_sam2", lambda **kwargs: fake_sam2)
    monkeypatch.setattr(srv, "BANK", FakeBank())

    srv._run_video_job(job["job_id"])

    assert srv.JOBS[job["job_id"]]["status"] == "done"
    assert fake_sam2.calls == [[(2, 3, 12, 12)]]
    run = json.load(open(tmp_path / job["job_id"] / "run.json"))
    assert run["header"]["mode"] == "sam2"
    assert run["header"]["sam"]["backend"] == "sam2"
    assert run["header"]["sam"]["roi_expand"] == srv.DEFAULT_ROI_EXPAND
    assert run["frames"][0]["segments"][0]["backend"] == "sam2"
    assert run["frames"][0]["motion_debug"]["rois"] == [[2, 3, 12, 12]]


def test_run_video_job_state_machine_error(monkeypatch, tmp_path, srv):
    job = _job(tmp_path)
    srv.JOBS[job["job_id"]] = job
    monkeypatch.setattr(srv, "_estimate_total", lambda job: 1)
    monkeypatch.setattr(srv, "build_motion_guided_sam2",
                        lambda **kwargs: object())
    monkeypatch.setattr(srv, "_job_frames", lambda job: [])
    monkeypatch.setattr(srv, "process_sequence",
                        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("boom")))

    srv._run_video_job(job["job_id"])
    assert srv.JOBS[job["job_id"]]["status"] == "error"
    assert "boom" in srv.JOBS[job["job_id"]]["error"]


def test_max_queued_jobs_rejects_before_upload(tmp_path, srv):
    srv.MAX_QUEUED_JOBS = 1
    srv.JOBS["busy"] = dict(_job(tmp_path, "busy"), status="queued")
    client = TestClient(srv.app)
    r = client.post("/api/video/jobs",
                    files={"video": ("clip.mp4", b"video", "video/mp4")})
    assert r.status_code == 429


def test_retention_eviction_deletes_oldest_finished(tmp_path, srv):
    srv.MAX_RETAINED_JOBS = 1
    old = _job(tmp_path, "old")
    new = _job(tmp_path, "new")
    old.update(status="done", created=1.0)
    new.update(status="error", created=2.0)
    srv.JOBS["old"] = old
    srv.JOBS["new"] = new
    srv._evict_finished_jobs()
    assert "old" not in srv.JOBS
    assert "new" in srv.JOBS
    assert not os.path.exists(old["dir"])


def test_delete_running_returns_409(tmp_path, srv):
    srv.JOBS["run"] = dict(_job(tmp_path, "run"), status="running")
    client = TestClient(srv.app)
    r = client.delete("/api/video/jobs/run")
    assert r.status_code == 409
