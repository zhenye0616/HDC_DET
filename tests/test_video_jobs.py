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
    monkeypatch.setenv(
        "HDC_VIDEO_RULE_PATH", str(tmp_path / "missing_video_rule.json")
    )
    sys.modules.pop("hdc_det.server", None)
    server = importlib.import_module("hdc_det.server")
    with server.JOBS_LOCK:
        server.JOBS.clear()
    server.VIDEO_ROOT = str(tmp_path)
    server.MAX_RETAINED_JOBS = 10
    server.MAX_QUEUED_JOBS = 4
    return server


def _job(tmp_path, job_id="abc12345", seed_box=(2, 3, 14, 15)):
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
        "params": {
            "seed_box": list(seed_box),
            "seed_frame": 0,
            "fps": None,
            "max_long_side": 1024,
            "max_frames": None,
            "start": None,
            "end": None,
        },
        "dir": str(job_dir),
        "upload_path": None,
    }


class FakeVideoPredictor:
    """Scripts two propagated frames: one masked, one empty."""

    def __init__(self):
        self.seed = None

    def init_state(self, video_path=None, offload_video_to_cpu=False):
        return {"video_path": video_path}

    def add_new_points_or_box(self, state, frame_idx=0, obj_id=1, box=None):
        self.seed = (frame_idx, obj_id, box)

    def propagate_in_video(self, state):
        h, w = 24, 32
        # frame 0: a 10x10 positive blob -> ~100px mask, inside the area gate
        masked = np.full((1, h, w), -1.0, dtype=np.float32)
        masked[0, 5:15, 8:18] = 5.0
        yield 0, [1], masked
        # frame 1: all-negative logits -> no mask -> bbox None, empty segments
        empty = np.full((1, h, w), -1.0, dtype=np.float32)
        yield 1, [1], empty


class FakeBank:
    def query(self, mask):
        return 0.8, "MATCH_STRICT", (0, 0, 0)


def test_confirmation_rerender_does_not_rewrite_raw_frame(
    monkeypatch, tmp_path, srv
):
    job_dir = tmp_path / "artifacts"
    (job_dir / "frames").mkdir(parents=True)
    (job_dir / "raw_frames").mkdir()
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    record = {"bbox": None, "area": 0}
    srv._write_frame_artifacts(
        str(job_dir), 0, frame, record, include_raw=True
    )

    class RawWriteMustNotRun:
        @staticmethod
        def fromarray(_frame):
            raise AssertionError("confirmation pass rewrote a raw frame")

    monkeypatch.setattr(srv, "Image", RawWriteMustNotRun)
    srv._write_frame_artifacts(
        str(job_dir), 0, frame, record, include_raw=False
    )

    assert (job_dir / "frames" / "0000.png").is_file()
    assert (job_dir / "raw_frames" / "0000.png").is_file()


def test_run_video_job_seed_box_propagates_to_done(monkeypatch, tmp_path, srv):
    job = _job(tmp_path)
    srv.JOBS[job["job_id"]] = job
    frames = [(0, np.zeros((24, 32, 3), dtype=np.uint8)),
              (1, np.zeros((24, 32, 3), dtype=np.uint8))]
    predictor = FakeVideoPredictor()
    monkeypatch.setattr(srv, "_estimate_total", lambda job: 2)
    monkeypatch.setattr(srv, "_job_frames", lambda job: frames)
    monkeypatch.setattr(srv, "build_video_predictor", lambda **kwargs: predictor)
    monkeypatch.setattr(srv, "BANK", FakeBank())

    srv._run_video_job(job["job_id"])

    assert srv.JOBS[job["job_id"]]["status"] == "done"
    assert srv.JOBS[job["job_id"]]["processed_frames"] == 2
    # the seed box reached the predictor
    assert list(predictor.seed[2]) == [2.0, 3.0, 14.0, 15.0]

    assert os.path.exists(tmp_path / job["job_id"] / "run.json")
    assert os.path.exists(tmp_path / job["job_id"] / "frames" / "0000.png")
    assert os.path.exists(tmp_path / job["job_id"] / "frames" / "0001.png")
    assert os.path.exists(
        tmp_path / job["job_id"] / "raw_frames" / "0000.png"
    )
    assert os.path.exists(
        tmp_path / job["job_id"] / "raw_frames" / "0001.png"
    )

    run = json.load(open(tmp_path / job["job_id"] / "run.json"))
    # leaned header: no mode / sam fields
    assert "mode" not in run["header"]
    assert "sam" not in run["header"]
    assert run["header"]["device"] == srv.DEVICE
    assert run["decision"]["verdict"] == "RUNTIME_RULE_NOT_LOCKED"
    assert run["decision"]["confirmed"] is False
    assert run["decision"]["rule"] == {
        "threshold": srv.VIDEO_RULE.threshold,
        "window_observations": srv.VIDEO_RULE.window_observations,
        "min_hits": srv.VIDEO_RULE.min_hits,
    }
    assert srv.JOBS[job["job_id"]]["video_decision"] == run["decision"]

    rows = run["frames"]
    assert len(rows) == 2
    # every row carries `segments`; no motion / tracks / confirmed keys survive
    for row in rows:
        assert "segments" in row
        assert not {"motion", "tracks", "confirmed", "motion_debug"} & set(row)
    # frame 0 matched -> one segment; frame 1 empty -> zero segments
    assert len(rows[0]["segments"]) == 1
    seg = rows[0]["segments"][0]
    assert seg["verdict"] == "MATCH_STRICT"
    assert set(seg) == {
        "bbox", "score", "verdict", "pose", "polygon",
        "match_polygon", "match_source",
    }
    assert rows[1]["segments"] == []

    client = TestClient(srv.app)
    response = client.get(f"/api/video/jobs/{job['job_id']}/run")
    assert response.status_code == 200
    payload = response.json()
    assert payload["raw_frame_urls"] == [
        f"/api/video/jobs/{job['job_id']}/raw-frames/0",
        f"/api/video/jobs/{job['job_id']}/raw-frames/1",
    ]
    assert client.get(payload["raw_frame_urls"][0]).status_code == 200


def test_run_video_job_state_machine_error(monkeypatch, tmp_path, srv):
    job = _job(tmp_path)
    srv.JOBS[job["job_id"]] = job
    monkeypatch.setattr(srv, "_estimate_total", lambda job: 1)
    monkeypatch.setattr(srv, "build_video_predictor",
                        lambda **kwargs: FakeVideoPredictor())
    monkeypatch.setattr(srv, "_job_frames", lambda job: [])
    monkeypatch.setattr(
        srv, "segment_and_match",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("boom")))

    srv._run_video_job(job["job_id"])
    assert srv.JOBS[job["job_id"]]["status"] == "error"
    assert "boom" in srv.JOBS[job["job_id"]]["error"]


def test_post_without_seed_box_queues_auto_seed_job(tmp_path, srv):
    client = TestClient(srv.app)
    r = client.post("/api/video/jobs",
                    files={"video": ("clip.mp4", b"video", "video/mp4")})
    assert r.status_code < 400
    job_id = r.json()["job_id"]
    assert srv.JOBS[job_id]["params"]["seed_box"] is None


def test_post_seed_box_auto_keyword_maps_to_none(tmp_path, srv):
    client = TestClient(srv.app)
    r = client.post("/api/video/jobs",
                    data={"seed_box": "auto"},
                    files={"video": ("clip.mp4", b"video", "video/mp4")})
    assert r.status_code < 400
    assert srv.JOBS[r.json()["job_id"]]["params"]["seed_box"] is None


def test_post_rejects_sampling_rate_outside_locked_rule(tmp_path, srv):
    srv.VIDEO_RULE_PROVENANCE["sampling_fps"] = 6.0
    client = TestClient(srv.app)
    r = client.post(
        "/api/video/jobs",
        data={"seed_box": "auto", "fps": "5"},
        files={"video": ("clip.mp4", b"video", "video/mp4")},
    )
    assert r.status_code == 400
    assert "requires fps=6.0" in r.json()["detail"]


def test_run_video_job_auto_seed_renders_topk_selected_track(monkeypatch,
                                                             tmp_path, srv):
    job = _job(tmp_path, job_id="auto1234", seed_box=(0, 0, 0, 0))
    job["params"]["seed_box"] = None
    srv.JOBS[job["job_id"]] = job
    frames = [(0, np.zeros((24, 32, 3), dtype=np.uint8)),
              (1, np.zeros((24, 32, 3), dtype=np.uint8))]
    predictor = FakeVideoPredictor()
    monkeypatch.setattr(srv, "_estimate_total", lambda job: 2)
    monkeypatch.setattr(srv, "_job_frames", lambda job: frames)
    monkeypatch.setattr(srv, "build_video_predictor", lambda **kwargs: predictor)
    monkeypatch.setattr(srv, "BANK", FakeBank())
    proposals = [
        {"row": 0, "box": [1, 2, 11, 12], "confidence": 0.9},
        {"row": 1, "box": [4, 5, 16, 17], "confidence": 0.4},
    ]
    monkeypatch.setattr(srv, "propose_seed_box", lambda frames: proposals)

    selection_summary = {"support_floor_4_of_7": 0.72}
    candidate_summaries = [
        {"rank": 1, "support_floor_4_of_7": 0.4},
        {"rank": 2, "support_floor_4_of_7": 0.72},
    ]

    def fake_select(frames_arg, proposals_arg, bank, predictor_arg, **kwargs):
        assert [index for index, _rgb in frames_arg] == [0, 1]
        assert proposals_arg is proposals
        records = srv.segment_and_match(
            frames_arg,
            proposals[1]["box"],
            bank,
            predictor_arg,
            seed_frame=proposals[1]["row"],
        )
        return {
            "rank": 2,
            "proposal": proposals[1],
            "records": records,
            "summary": selection_summary,
            "candidates": candidate_summaries,
        }

    monkeypatch.setattr(srv, "select_seed_candidate", fake_select)

    srv._run_video_job(job["job_id"])

    assert srv.JOBS[job["job_id"]]["status"] == "done"
    # The HDC-selected rank-2 row/box reached the predictor.
    assert predictor.seed[0] == 1
    assert list(predictor.seed[2]) == [4.0, 5.0, 16.0, 17.0]
    # the chosen seed is recorded on the job and in the run header
    assert srv.JOBS[job["job_id"]]["seed"] == {
        "mode": "auto",
        "strategy": "topk_sam_hdc",
        "row": 1,
        "box": [4, 5, 16, 17],
        "confidence": 0.4,
        "candidate_rank": 2,
        "candidate_count": 2,
        "selection": selection_summary,
        "candidates": candidate_summaries,
    }
    run = json.load(open(tmp_path / job["job_id"] / "run.json"))
    assert run["header"]["seed"]["mode"] == "auto"
    assert run["header"]["seed"]["candidate_rank"] == 2
    assert srv.JOBS[job["job_id"]]["phase"] == "done"


def test_run_video_job_auto_seed_no_candidates_errors(monkeypatch, tmp_path, srv):
    job = _job(tmp_path, job_id="auto0000")
    job["params"]["seed_box"] = None
    srv.JOBS[job["job_id"]] = job
    monkeypatch.setattr(srv, "_estimate_total", lambda job: 1)
    monkeypatch.setattr(srv, "_job_frames", lambda job: [])
    monkeypatch.setattr(srv, "propose_seed_box", lambda frames: [])

    srv._run_video_job(job["job_id"])
    assert srv.JOBS[job["job_id"]]["status"] == "error"
    assert "auto-seed" in srv.JOBS[job["job_id"]]["error"]


def test_post_rejects_malformed_seed_box(tmp_path, srv):
    client = TestClient(srv.app)
    r = client.post("/api/video/jobs",
                    data={"seed_box": "1,2,3"},
                    files={"video": ("clip.mp4", b"video", "video/mp4")})
    assert r.status_code == 400
    assert "seed_box" in r.json()["detail"]


def test_max_queued_jobs_rejects_before_upload(tmp_path, srv):
    srv.MAX_QUEUED_JOBS = 1
    srv.JOBS["busy"] = dict(_job(tmp_path, "busy"), status="queued")
    client = TestClient(srv.app)
    r = client.post("/api/video/jobs",
                    data={"seed_box": "2,3,14,15"},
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
