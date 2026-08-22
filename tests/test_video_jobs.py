import asyncio
import copy
import importlib
import io
import json
import os
import sys
import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient


PUBLIC_FORBIDDEN_KEYS = {
    "model",
    "auto_seed_strategy",
    "strategy",
    "detector_model",
    "detector_revision",
    "confidence_threshold",
    "selection",
    "candidates",
    "sha256",
    "provenance",
    "rule_provenance",
    "error_type",
    "model_prepare_seconds",
    "auto_proposal_seconds",
    "auto_selection_seconds",
    "debug",
    "match_polygon",
    "match_source",
    "pooled_score",
    "scored_observation_count",
    "max_hits_in_window",
    "usable_observation_count",
    "quality_miss_observation_indices",
    "confirmation_before_complete_window_gate",
    "provisional_decision_seconds",
    "continuity_source",
    "diagnostic_only",
    "device",
    "dim",
    "gamma",
    "canon",
    "grid",
    "frame_render_queue_size",
    "video_upload_chunk_size",
    "annotated_frame_pngs",
    "max_upload_bytes",
    "max_job_frames",
    "max_long_side",
    "max_frame_pixels",
    "max_job_decoded_pixels",
    "max_job_output_bytes",
}
PUBLIC_FORBIDDEN_TEXT = (
    "facebook/sam",
    "google/owl",
    "owlv2_semantic",
    "topk_sam_hdc",
    "motion_topk_sam_hdc",
)


def _assert_public_nondisclosure(value):
    """Recursively reject implementation details and host absolute paths."""
    if isinstance(value, dict):
        for key, item in value.items():
            assert key not in PUBLIC_FORBIDDEN_KEYS
            if key == "path" and item is not None:
                assert not os.path.isabs(str(item))
            _assert_public_nondisclosure(item)
    elif isinstance(value, list):
        for item in value:
            _assert_public_nondisclosure(item)
    elif isinstance(value, str):
        lowered = value.lower()
        assert all(fragment not in lowered for fragment in PUBLIC_FORBIDDEN_TEXT)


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
        server.PENDING_UPLOADS = 0
    server._PREDICTOR_CACHE.clear()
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
        "target_preset": "drone",
        "source": {"type": "frames_dir", "path": str(tmp_path)},
        "processed_frames": 0,
        "total_frames": None,
        "width": None,
        "height": None,
        "params": {
            "target_preset": "drone",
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
        self.frame_count = 0

    def init_state(self, video_path=None, offload_video_to_cpu=False):
        self.frame_count = len(
            [name for name in os.listdir(video_path) if name.endswith(".jpg")]
        )
        return {"video_path": video_path}

    def add_new_points_or_box(self, state, frame_idx=0, obj_id=1, box=None):
        self.seed = (frame_idx, obj_id, box)

    def propagate_in_video(
        self, state, start_frame_idx=None, reverse=False, **_kwargs
    ):
        h, w = 24, 32
        start = self.seed[0] if start_frame_idx is None else start_frame_idx
        rows = (
            range(start, -1, -1)
            if reverse
            else range(start, self.frame_count)
        )
        for row in rows:
            logits = np.full((1, h, w), -1.0, dtype=np.float32)
            # frame 0: a 10x10 blob inside the area gate; later rows empty.
            if row == 0:
                logits[0, 5:15, 8:18] = 5.0
            yield row, [1], logits

    def reset_state(self, _state):
        return None


class FakeBank:
    def query(self, mask):
        return 0.8, "MATCH_STRICT", (0, 0, 0)


def _matched_record(index):
    return {
        "index": index,
        "track_id": 1,
        "track_alive": True,
        "bbox": [8, 5, 10, 10],
        "area": 100,
        "score": 0.8,
        "verdict": "MATCH_STRICT",
        "pose": [0.0, 0.0, 0.0],
        "polygon": [[8, 5], [18, 5], [18, 15], [8, 15]],
        "match_polygon": [[8, 5], [18, 5], [18, 15], [8, 15]],
        "match_source": "sam_mask",
    }


def test_confirmation_rerender_does_not_rewrite_raw_frame(
    monkeypatch, tmp_path, srv
):
    monkeypatch.setattr(srv, "RENDER_ANNOTATED_FRAMES", True)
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


def test_frame_render_queue_publishes_delta_before_close(tmp_path, srv):
    job = _job(tmp_path, job_id="live1234")
    job.update(status="running", phase="propagating", frame_rows=[])
    srv.JOBS[job["job_id"]] = job
    (tmp_path / job["job_id"] / "frames").mkdir()
    (tmp_path / job["job_id"] / "raw_frames").mkdir()
    frame = np.zeros((24, 32, 3), dtype=np.uint8)

    output = srv._FrameRenderQueue(
        job["job_id"], job["dir"], maxsize=1
    )
    try:
        output.submit(_matched_record(0), frame)
        output.submit(_matched_record(1), frame)
        # A published delta must be available while the output consumer is
        # still alive; closing the entire job is not a prerequisite.
        output._queue.join()
        assert output._thread.is_alive()

        client = TestClient(srv.app)
        assert client.get(
            f"/api/video/jobs/{job['job_id']}/run"
        ).status_code == 404
        response = client.get(
            f"/api/video/jobs/{job['job_id']}/progress?after=1"
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["complete"] is False
        assert payload["decision"] is None
        assert payload["processed_frames"] == 2
        assert payload["offset"] == 1
        assert payload["next_offset"] == 2
        assert "model" not in payload["header"]
        assert (
            payload["header"]["playback_buffer_frames"]
            == srv.PLAYBACK_BUFFER_FRAMES
        )
        assert [row["index"] for row in payload["frames"]] == [1]
        assert payload["raw_frame_urls"] == [
            f"/api/video/jobs/{job['job_id']}/raw-frames/1"
        ]
        assert client.get(payload["raw_frame_urls"][0]).status_code == 200
        assert client.get(payload["frame_urls"][0]).status_code == 200
    finally:
        output.close()


def test_provisional_decision_suppresses_short_prefix_confirmation(srv):
    rule = type(srv.VIDEO_RULE)(
        threshold=0.5, window_observations=3, min_hits=2
    )
    provenance = {
        "runtime_ready": True,
        "min_video_observations": 2,
        "min_bbox_longest_side": 1,
        "min_largest_component_fraction": 0.5,
    }
    records = []
    for index in range(2):
        record = _matched_record(index)
        record["quality"] = {
            "bbox_longest_side": 10,
            "largest_component_fraction": 1.0,
        }
        records.append(record)

    qualified = srv._qualified_runtime_video_decision(
        records, rule, provenance
    )
    provisional = srv._provisional_video_decision(
        records, rule, provenance
    )

    assert qualified["confirmed"] is True
    assert provisional["confirmation_before_complete_window_gate"] is True
    assert provisional["confirmed"] is False
    assert provisional["verdict"] == "GATHERING_EVIDENCE"
    assert provisional["first_confirmation_window"] is None
    assert provisional["hit_observation_indices"] == [0, 1]
    assert provisional["window_complete"] is False
    assert provisional["final"] is False
    assert provisional["revision"] == 2
    assert provisional["as_of_observation"] == 1


def test_live_provisional_decision_is_atomic_latched_and_incomplete_on_error(
    tmp_path, srv
):
    job = _job(tmp_path, job_id="liveconf")
    job.update(status="running", phase="propagating", frame_rows=[])
    srv.JOBS[job["job_id"]] = job
    (tmp_path / job["job_id"] / "frames").mkdir()
    (tmp_path / job["job_id"] / "raw_frames").mkdir()
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    rule = type(srv.VIDEO_RULE)(
        threshold=0.5, window_observations=3, min_hits=2
    )
    provenance = {
        "runtime_ready": True,
        "min_video_observations": 3,
        "min_bbox_longest_side": 1,
        "min_largest_component_fraction": 0.5,
    }

    def decision_record(index, *, score=0.8, usable=True):
        record = _matched_record(index)
        record["score"] = score
        record["verdict"] = (
            "MATCH_STRICT" if score >= rule.threshold else "REJECT"
        )
        record["quality"] = {
            "bbox_longest_side": 10,
            "largest_component_fraction": 1.0 if usable else 0.1,
        }
        return record

    output = srv._FrameRenderQueue(
        job["job_id"],
        job["dir"],
        maxsize=1,
        provisional_decision_builder=lambda prefix: (
            srv._provisional_video_decision(prefix, rule, provenance)
        ),
    )
    client = TestClient(srv.app)
    try:
        output.submit(decision_record(0), frame)
        output.submit(decision_record(1), frame)
        output._queue.join()
        early = client.get(
            f"/api/video/jobs/{job['job_id']}/progress"
        ).json()
        assert early["decision"] is None
        assert early["next_offset"] == 2
        assert early["processed_frames"] == 2
        assert early["provisional_decision"] == {
            "confirmed": False,
            "eligible": False,
            "verdict": "INSUFFICIENT_EVIDENCE",
            "observation_count": 2,
            "hit_count": 2,
            "hit_observation_indices": [0, 1],
            "usable_observation_indices": [0, 1],
            "confidence": 0.8,
            "rule": {
                "threshold": 0.5,
                "window_observations": 3,
                "min_hits": 2,
            },
            "track_confirmation": {
                "confirmed": True,
                "latched": True,
                "currently_confirmed": True,
                "verdict": "TRACK_CONFIRMED",
                "required_consecutive_hits": 2,
                "max_consecutive_hits": 2,
                "confirmation_observation_index": 1,
                "tracked_observation_indices": [0, 1],
                "hit_observation_indices": [0, 1],
                "confirmed_observation_indices": [1],
                "post_confirmation_recheck_miss_indices": [],
                "post_confirmation_track_lost_indices": [],
            },
            "final": False,
            "revision": 2,
            "as_of_observation": 1,
            "window_complete": False,
        }

        # A complete temporal window has support, but only two records pass
        # the quality gate, so authoritative live confirmation still waits.
        output.submit(decision_record(2, usable=False), frame)
        output._queue.join()
        gated = client.get(
            f"/api/video/jobs/{job['job_id']}/progress?after=2"
        ).json()
        assert gated["next_offset"] == 3
        assert gated["provisional_decision"]["window_complete"] is True
        assert gated["provisional_decision"]["confirmed"] is False
        assert gated["provisional_decision"][
            "first_confirmation_window"
        ] == {
            "start_observation": 0,
            "end_observation": 2,
            "hits": 2,
        }
        assert "confirmed_as_of_observation" not in (
            gated["provisional_decision"]
        )

        # A later usable miss satisfies eligibility. Preserve temporal onset
        # at frame 2, while reporting that all live gates cleared at frame 3.
        output.submit(decision_record(3, score=0.1), frame)
        output._queue.join()
        live = client.get(
            f"/api/video/jobs/{job['job_id']}/progress?after=3"
        ).json()
        provisional = live["provisional_decision"]
        assert live["next_offset"] == 4
        assert provisional["revision"] == live["next_offset"]
        assert provisional["as_of_observation"] == 3
        assert provisional["confirmed"] is True
        assert provisional["first_confirmation_window"][
            "end_observation"
        ] == 2
        assert provisional["confirmed_as_of_observation"] == 3
        assert max(provisional["hit_observation_indices"]) < live["next_offset"]
        assert (tmp_path / "liveconf" / "raw_frames" / "0003.png").is_file()
        assert output.provisional_decision_seconds > 0

        # A terminal worker failure cannot turn this prefix into a final result.
        with srv.JOBS_LOCK:
            job.update(
                status="error", phase="error", error="late predictor failure"
            )
        failed = client.get(
            f"/api/video/jobs/{job['job_id']}/progress?after=4"
        ).json()
        assert failed["complete"] is True
        assert failed["decision"] is None
        assert failed["provisional_decision"]["confirmed"] is True
        assert failed["provisional_decision"]["final"] is False
        assert failed["provisional_decision"]["revision"] == 4
        assert failed["error"] == srv.PUBLIC_JOB_ERROR
    finally:
        output.close()


def test_frame_render_queue_applies_bounded_backpressure(
    monkeypatch, tmp_path, srv
):
    job = _job(tmp_path, job_id="bound123")
    job.update(status="running", phase="propagating", frame_rows=[])
    srv.JOBS[job["job_id"]] = job
    (tmp_path / job["job_id"] / "frames").mkdir()
    (tmp_path / job["job_id"] / "raw_frames").mkdir()
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    writer_entered = threading.Event()
    release_writer = threading.Event()
    third_submitted = threading.Event()
    original_write = srv._write_frame_artifacts

    def blocking_write(*args, **kwargs):
        frame_no = args[1]
        if frame_no == 0:
            writer_entered.set()
            assert release_writer.wait(2)
        return original_write(*args, **kwargs)

    monkeypatch.setattr(srv, "_write_frame_artifacts", blocking_write)
    output = srv._FrameRenderQueue(
        job["job_id"], job["dir"], maxsize=1
    )
    producer = None
    try:
        output.submit(_matched_record(0), frame)
        assert writer_entered.wait(2)
        queued_record = _matched_record(1)
        output.submit(queued_record, frame)
        queued_record["index"] = 999  # consumer must see enqueue-time state

        def submit_third():
            output.submit(_matched_record(2), frame)
            third_submitted.set()

        producer = threading.Thread(target=submit_third)
        producer.start()
        assert not third_submitted.wait(0.05)
        release_writer.set()
        assert third_submitted.wait(2)
    finally:
        release_writer.set()
        if producer is not None:
            producer.join(timeout=2)
        output.close()

    assert [row["index"] for row in job["frame_rows"]] == [0, 1, 2]


def test_frame_render_failure_unblocks_full_queue(
    monkeypatch, tmp_path, srv
):
    job = _job(tmp_path, job_id="fail1234")
    job.update(status="running", phase="propagating", frame_rows=[])
    srv.JOBS[job["job_id"]] = job
    (tmp_path / job["job_id"] / "frames").mkdir()
    (tmp_path / job["job_id"] / "raw_frames").mkdir()
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    writer_entered = threading.Event()
    release_writer = threading.Event()
    producer_finished = threading.Event()
    producer_errors = []

    def failing_write(*_args, **_kwargs):
        writer_entered.set()
        assert release_writer.wait(2)
        raise OSError("disk unavailable")

    monkeypatch.setattr(srv, "_write_frame_artifacts", failing_write)
    output = srv._FrameRenderQueue(
        job["job_id"], job["dir"], maxsize=1
    )
    producer = None
    try:
        output.submit(_matched_record(0), frame)
        assert writer_entered.wait(2)
        output.submit(_matched_record(1), frame)

        def submit_third():
            try:
                output.submit(_matched_record(2), frame)
            except Exception as error:
                producer_errors.append(error)
            finally:
                producer_finished.set()

        producer = threading.Thread(target=submit_third)
        producer.start()
        assert not producer_finished.wait(0.05)
        release_writer.set()
        assert producer_finished.wait(2)
        with pytest.raises(RuntimeError, match="disk unavailable"):
            output.close()
    finally:
        release_writer.set()
        if producer is not None:
            producer.join(timeout=2)
        if not output._closed:
            with pytest.raises(RuntimeError, match="disk unavailable"):
                output.close()

    assert producer_errors
    assert not output._thread.is_alive()


def test_frame_render_queue_enforces_output_byte_budget(
    monkeypatch, tmp_path, srv
):
    job = _job(tmp_path, job_id="quota123")
    job.update(status="running", phase="propagating", frame_rows=[])
    srv.JOBS[job["job_id"]] = job
    (tmp_path / job["job_id"] / "frames").mkdir()
    (tmp_path / job["job_id"] / "raw_frames").mkdir()
    monkeypatch.setattr(srv, "MAX_JOB_OUTPUT_BYTES", 5)
    monkeypatch.setattr(srv, "_write_frame_artifacts", lambda *_a, **_k: 6)

    output = srv._FrameRenderQueue(job["job_id"], job["dir"], maxsize=1)
    output.submit(
        _matched_record(0), np.zeros((24, 32, 3), dtype=np.uint8)
    )
    output._queue.join()
    with pytest.raises(RuntimeError, match="output exceeds byte budget"):
        output.close()
    assert job["frame_rows"] == []


def test_progress_error_payload_is_terminal(tmp_path, srv):
    job = _job(tmp_path, job_id="error123")
    job.update(
        status="error",
        phase="error",
        error="predictor failed",
        frame_rows=[],
    )
    srv.JOBS[job["job_id"]] = job
    client = TestClient(srv.app)
    response = client.get(
        f"/api/video/jobs/{job['job_id']}/progress"
    )
    assert response.status_code == 200
    assert response.json()["complete"] is True
    assert response.json()["error"] == srv.PUBLIC_JOB_ERROR
    assert "predictor failed" not in response.text
    status = client.get(f"/api/video/jobs/{job['job_id']}")
    listing = client.get("/api/video/jobs")
    for public_response in (status, listing):
        assert srv.PUBLIC_JOB_ERROR in public_response.text
        assert "predictor failed" not in public_response.text
        _assert_public_nondisclosure(public_response.json())


def test_state_reports_only_customer_required_runtime_config(monkeypatch, srv):
    monkeypatch.setattr(
        srv.bank_registry,
        "bank_summary",
        lambda *_args, **_kwargs: {
            "id": "test-bank",
            "name": "Test bank",
            "families": ["shahed"],
            "has_pose_sweep": False,
        },
    )

    class StateBank:
        M = np.zeros((2, 1), dtype=np.uint8)

    monkeypatch.setattr(srv, "BANK", StateBank())
    payload = TestClient(srv.app).get("/api/state").json()

    assert set(payload) == {"target_presets", "limits", "bank"}
    assert payload["limits"] == {
        "max_queued_jobs": srv.MAX_QUEUED_JOBS,
        "max_retained_jobs": srv.MAX_RETAINED_JOBS,
    }
    assert payload["bank"] == {
        "id": "test-bank",
        "name": "Test bank",
        "has_pose_sweep": False,
        "strict": srv.STRICT_THRESHOLD,
        "loose": srv.LOOSE_THRESHOLD,
        "video_rule": {
            "threshold": srv.VIDEO_RULE.threshold,
            "window_observations": srv.VIDEO_RULE.window_observations,
            "min_hits": srv.VIDEO_RULE.min_hits,
        },
    }
    assert [preset["id"] for preset in payload["target_presets"]] == [
        "drone",
        "tank",
    ]
    assert payload["target_presets"] == [
        {"id": "drone", "bank_id": "shahed136"},
        {"id": "tank", "bank_id": "t72_v1"},
    ]
    _assert_public_nondisclosure(payload)


def test_reference_libraries_are_lean_fixed_preset_previews(monkeypatch, srv):
    preset_paths = {
        "drone": "/private/runtime/drone-bank.npz",
        "tank": "/private/runtime/tank-bank.npz",
    }
    monkeypatch.setattr(srv, "TARGET_PRESET_BANK_PATHS", preset_paths)
    summary_calls = []
    sample_calls = []

    def summary(path, *, active):
        summary_calls.append((path, active))
        preset = "drone" if path == preset_paths["drone"] else "tank"
        return {
            "id": f"{preset}-bank",
            "name": f"{preset.title()} references",
            "path": path,
            "views": 101 if preset == "drone" else 202,
            "families": {"private-family": 999},
            "active": True,
        }

    def samples(path, limit):
        sample_calls.append((path, limit))
        return [{
            "index": 7,
            "family": "private-family",
            "source_group": "/private/source",
            "mask_path": "/private/mask.png",
            "pose": [1.0, 2.0, 3.0],
        }]

    monkeypatch.setattr(srv.bank_registry, "bank_summary", summary)
    monkeypatch.setattr(srv.bank_registry, "sample_memories", samples)

    client = TestClient(srv.app)
    response = client.get("/api/reference-libraries?limit=999")

    assert response.status_code == 200
    assert response.json() == {
        "libraries": [
            {
                "preset": "drone",
                "id": "drone-bank",
                "name": "Drone references",
                "memory_count": 101,
                "samples": [{
                    "index": 7,
                    "thumb": (
                        "/api/bank/memories/7.png?bank=drone-bank"
                    ),
                }],
            },
            {
                "preset": "tank",
                "id": "tank-bank",
                "name": "Tank references",
                "memory_count": 202,
                "samples": [{
                    "index": 7,
                    "thumb": "/api/bank/memories/7.png?bank=tank-bank",
                }],
            },
        ],
    }
    assert summary_calls == [
        (preset_paths["drone"], False),
        (preset_paths["tank"], False),
    ]
    assert sample_calls == [
        (preset_paths["drone"], 12),
        (preset_paths["tank"], 12),
    ]
    assert "/api/reference-libraries" in (
        client.get("/openapi.json").json()["paths"]
    )
    _assert_public_nondisclosure(response.json())


def test_dev_bank_api_is_hidden_by_default(srv):
    client = TestClient(srv.app)

    assert client.get("/api/banks").status_code == 404
    assert client.get("/api/bank/memories").status_code == 404
    assert client.post(
        "/api/banks/activate", data={"bank": "t72_v1"}
    ).status_code == 404
    schema_paths = client.get("/openapi.json").json()["paths"]
    assert "/api/banks" not in schema_paths
    assert "/api/banks/activate" not in schema_paths
    assert "/api/bank/memories" not in schema_paths


def test_dev_bank_list_uses_path_free_server_validated_selectors(monkeypatch, srv):
    monkeypatch.setattr(srv, "ENABLE_DEV_BANK_API", True)
    monkeypatch.setattr(
        srv.bank_registry,
        "list_banks",
        lambda _active: [{
            "id": "t72_v1",
            "name": "T72 V1",
            "path": "/private/runtime/data/banks/t72_v1.npz",
            "views": 2027,
            "families": {"render": 1818, "real": 209},
            "has_pose_sweep": True,
            "has_manifest": True,
            "active": False,
        }],
    )

    payload = TestClient(srv.app).get("/api/banks").json()

    assert payload["banks"][0]["path"] == "t72_v1"
    assert payload["banks"][0]["id"] == "t72_v1"
    _assert_public_nondisclosure(payload)


def test_public_thumb_selector_accepts_only_preset_bank_ids(monkeypatch, srv):
    monkeypatch.setattr(srv, "ENABLE_DEV_BANK_API", False)

    drone_path = os.path.abspath(srv.TARGET_PRESET_BANK_PATHS["drone"])
    tank_path = os.path.abspath(srv.TARGET_PRESET_BANK_PATHS["tank"])
    assert srv._public_thumb_bank_path("shahed136") == drone_path
    assert srv._public_thumb_bank_path("t72_v1") == tank_path

    with pytest.raises(srv.HTTPException) as exc_info:
        srv._public_thumb_bank_path("/private/unregistered-bank.npz")
    assert exc_info.value.status_code == 404


def test_public_job_endpoints_project_without_mutating_internal_provenance(
    tmp_path, srv
):
    job = _job(tmp_path, job_id="private1")
    private_bank = {
        "id": "t72_v1",
        "name": "T72 V1",
        "path": "/private/runtime/data/banks/t72_v1.npz",
        "sha256": "bank-secret-hash",
        "views": 2027,
        "families": {"render": 1818, "real": 209},
        "has_pose_sweep": True,
        "has_manifest": True,
        "strict": 0.70,
        "loose": 0.50,
        "video_rule": {
            "threshold": 0.68,
            "window_observations": 7,
            "min_hits": 4,
            "provenance": {
                "path": "/private/runtime/data/banks/t72_v1.rule.json",
                "sha256": "rule-secret-hash",
            },
        },
    }
    private_seed = {
        "mode": "auto",
        "target_preset": "tank",
        "strategy": "owlv2_semantic",
        "status": "selected",
        "row": 0,
        "box": [4.0, 5.0, 18.0, 17.0],
        "confidence_threshold": 0.5,
        "detector_model": "google/owlv2-base-patch16-ensemble",
        "detector_revision": "private-revision",
        "selection": {"private": True},
        "candidates": [{"private": True}],
    }
    private_decision = {
        "confirmed": True,
        "eligible": True,
        "verdict": "MATCH_FAMILY",
        "target_preset": "tank",
        "hit_observation_indices": [0],
        "usable_observation_indices": [0],
        "max_hits_in_window": 1,
        "pooled_score": 0.81,
        "first_confirmation_window": {
            "start_observation": 0,
            "end_observation": 0,
            "hits": 1,
        },
        "rule": {
            "threshold": 0.68,
            "window_observations": 7,
            "min_hits": 4,
        },
        "rule_provenance": {
            "path": "/private/runtime/data/banks/t72_v1.rule.json",
            "sha256": "rule-secret-hash",
        },
        "track_confirmation": {
            "confirmed": True,
            "latched": True,
            "currently_confirmed": True,
            "verdict": "TRACK_CONFIRMED",
            "required_consecutive_hits": 1,
            "max_consecutive_hits": 1,
            "confirmation_observation_index": 0,
            "tracked_observation_indices": [0],
            "hit_observation_indices": [0],
            "confirmed_observation_indices": [0],
            "post_confirmation_recheck_miss_indices": [],
            "post_confirmation_track_lost_indices": [],
            "continuity_source": "sam2_object_id",
            "diagnostic_only": True,
        },
    }
    private_timings = {
        "model_prepare_seconds": 1.2,
        "auto_proposal_seconds": 0.3,
        "auto_selection_seconds": 0.4,
        "source_decode_seconds": 0.5,
        "pipeline_fps": 6.1,
        "total_seconds": 12.0,
    }
    private_frame = {
        "index": 0,
        "debug": {"path": "/private/runtime/frame-debug.json"},
        "segments": [{
            "bbox": [4, 5, 14, 12],
            "score": 0.81,
            "verdict": "MATCH_STRICT",
            "pose": [15.0, -30.0, 60.0],
            "memory_index": 17,
            "polygon": [[4, 5], [18, 5], [18, 17]],
            "match_polygon": [[5, 6], [17, 6], [17, 16]],
            "match_source": "otsu_refined",
            "part_points": {
                "status": "placed",
                "point_set": "barrel_tip",
                "experimental": False,
                "qualified": False,
                "accuracy_qualified": False,
                "decision_role": "display_only",
                "identity_pose": [15.0, -30.0, 60.0],
                "display_pose": [30.0, -30.0, 60.0],
                "pose_source": "best_first_hand",
                "pose_confidence": "known",
                "display_memory_index": 12,
                "display_score": 0.79,
                "display_margin": 0.03,
                "alias_count": 2,
                "pose_key": "private-pose-key",
                "gate": 0.42,
                "threshold": 0.6,
                "blocked": False,
                "points": [{
                    "name": "barrel_tip",
                    "part": "BARREL",
                    "x": 17.0,
                    "y": 6.0,
                    "label": "BARREL TIP",
                    "identified": True,
                }],
            },
            "debug": {"model": "private-frame-stage"},
        }],
    }
    job.update(
        status="done",
        phase="done",
        target_preset="tank",
        source={"type": "frames_dir", "path": "/private/customer/frames"},
        processed_frames=1,
        total_frames=1,
        model={
            "model": "facebook/sam2.1-hiera-tiny",
            "image_size": 1024,
            "mask_memory": 3,
        },
        bank=private_bank,
        seed=private_seed,
        sampling={"effective_fps": 6.0, "required_fps": 6.0},
        timings=private_timings,
        frame_rows=[private_frame],
        video_decision=private_decision,
    )
    internal_run = {
        "header": {
            "source": job["source"],
            "target_preset": "tank",
            "frame_count": 0,
            "width": 1024,
            "height": 576,
            "device": "mps",
            "model": job["model"],
            "bank": private_bank,
            "seed": private_seed,
            "sampling_fps": 6.0,
            "sampling": job["sampling"],
            "timings": private_timings,
        },
        "decision": private_decision,
        "frames": [private_frame],
    }
    run_path = tmp_path / job["job_id"] / "run.json"
    run_path.write_text(json.dumps(internal_run), encoding="utf-8")
    srv.JOBS[job["job_id"]] = job
    retained_before = copy.deepcopy(job)
    artifact_before = copy.deepcopy(internal_run)
    client = TestClient(srv.app)

    responses = [
        client.get("/api/video/jobs").json(),
        client.get(f"/api/video/jobs/{job['job_id']}").json(),
        client.get(f"/api/video/jobs/{job['job_id']}/progress").json(),
        client.get(f"/api/video/jobs/{job['job_id']}/run").json(),
    ]

    for payload in responses:
        _assert_public_nondisclosure(payload)
    public_run = responses[-1]
    assert public_run["header"]["source"] == {"type": "frames_dir"}
    assert public_run["header"]["bank"]["video_rule"] == {
        "threshold": 0.68,
        "window_observations": 7,
        "min_hits": 4,
    }
    assert public_run["header"]["timings"] == {
        "pipeline_fps": 6.1,
        "total_seconds": 12.0,
    }
    assert public_run["decision"]["confidence"] == 0.81
    assert public_run["decision"]["track_confirmation"] == {
        "confirmed": True,
        "latched": True,
        "currently_confirmed": True,
        "verdict": "TRACK_CONFIRMED",
        "required_consecutive_hits": 1,
        "max_consecutive_hits": 1,
        "confirmation_observation_index": 0,
        "tracked_observation_indices": [0],
        "hit_observation_indices": [0],
        "confirmed_observation_indices": [0],
        "post_confirmation_recheck_miss_indices": [],
        "post_confirmation_track_lost_indices": [],
    }
    public_frame = {
        "index": 0,
        "segments": [{
            "bbox": [4, 5, 14, 12],
            "score": 0.81,
            "verdict": "MATCH_STRICT",
            "pose": [15.0, -30.0, 60.0],
            "memory_index": 17,
            "polygon": [[4, 5], [18, 5], [18, 17]],
            "comparison_polygon": [[5, 6], [17, 6], [17, 16]],
            "part_points": {
                "status": "placed",
                "point_set": "barrel_tip",
                "experimental": False,
                "qualified": False,
                "accuracy_qualified": False,
                "decision_role": "display_only",
                "display_pose": [30.0, -30.0, 60.0],
                "pose_source": "best_first_hand",
                "pose_confidence": "known",
                "gate": 0.42,
                "threshold": 0.6,
                "blocked": False,
                "points": [{
                    "name": "barrel_tip",
                    "part": "BARREL",
                    "x": 17.0,
                    "y": 6.0,
                    "label": "BARREL TIP",
                    "identified": True,
                }],
            },
        }],
    }
    assert public_run["frames"] == [public_frame]
    assert responses[-2]["frames"] == [public_frame]
    assert srv.JOBS[job["job_id"]] == retained_before
    assert json.loads(run_path.read_text(encoding="utf-8")) == artifact_before


def test_console_boot_assets_are_local_and_cors_is_not_wildcard(srv):
    client = TestClient(srv.app)
    assert client.get("/").status_code == 200
    assert client.get("/support.js").status_code == 200
    assert client.get(
        "/assets/vendor/react-18.3.1.production.min.js"
    ).status_code == 200

    allowed = client.get(
        "/support.js", headers={"Origin": "http://127.0.0.1:7799"}
    )
    assert allowed.headers["access-control-allow-origin"] == (
        "http://127.0.0.1:7799"
    )
    blocked = client.get(
        "/support.js", headers={"Origin": "https://untrusted.example"}
    )
    assert "access-control-allow-origin" not in blocked.headers
    mutation = client.post(
        "/api/video/jobs",
        headers={"Origin": "https://untrusted.example"},
    )
    assert mutation.status_code == 403
    assert mutation.json()["detail"] == "untrusted request origin"


@pytest.mark.parametrize("raw", ["0", "-1", "not-a-number"])
def test_playback_buffer_setting_rejects_invalid_values(monkeypatch, srv, raw):
    monkeypatch.setenv("HDC_DET_PLAYBACK_BUFFER_FRAMES", raw)
    with pytest.raises(ValueError, match="HDC_DET_PLAYBACK_BUFFER_FRAMES"):
        srv._positive_int_env("HDC_DET_PLAYBACK_BUFFER_FRAMES", 3)


def test_playback_buffer_setting_defaults_to_three(monkeypatch, srv):
    monkeypatch.delenv("HDC_DET_PLAYBACK_BUFFER_FRAMES", raising=False)
    assert srv._positive_int_env("HDC_DET_PLAYBACK_BUFFER_FRAMES", 3) == 3


def test_manual_inference_and_frame_output_overlap(
    monkeypatch, tmp_path, srv
):
    predictor_waiting = threading.Event()
    release_predictor = threading.Event()
    first_artifact_written = threading.Event()

    class BlockingPredictor(FakeVideoPredictor):
        def propagate_in_video(self, state):
            h, w = 24, 32
            masked = np.full((1, h, w), -1.0, dtype=np.float32)
            masked[0, 5:15, 8:18] = 5.0
            yield 0, [1], masked
            predictor_waiting.set()
            assert release_predictor.wait(2)
            yield 1, [1], masked

    job = _job(tmp_path, job_id="overlap1")
    srv.JOBS[job["job_id"]] = job
    frames = [
        (0, np.zeros((24, 32, 3), dtype=np.uint8)),
        (1, np.zeros((24, 32, 3), dtype=np.uint8)),
    ]
    predictor = BlockingPredictor()
    monkeypatch.setattr(srv, "_estimate_total", lambda job: 2)
    monkeypatch.setattr(srv, "_job_frames", lambda job: frames)
    monkeypatch.setattr(srv, "build_video_predictor", lambda **kwargs: predictor)
    monkeypatch.setattr(srv, "BANK", FakeBank())
    original_write = srv._write_frame_artifacts

    def observe_write(*args, **kwargs):
        result = original_write(*args, **kwargs)
        if args[1] == 0 and kwargs.get("include_raw"):
            first_artifact_written.set()
        return result

    monkeypatch.setattr(srv, "_write_frame_artifacts", observe_write)
    worker = threading.Thread(target=srv._run_video_job, args=(job["job_id"],))
    worker.start()
    try:
        assert predictor_waiting.wait(2)
        # The CPU consumer commits frame 0 while the model owner is blocked
        # waiting to produce frame 1.
        assert first_artifact_written.wait(2)
    finally:
        release_predictor.set()
        worker.join(timeout=5)

    assert not worker.is_alive()
    assert srv.JOBS[job["job_id"]]["status"] == "done"


def test_run_video_job_seed_box_propagates_to_done(monkeypatch, tmp_path, srv):
    job = _job(tmp_path)
    # Prove that the job retains its startup-time playback contract rather
    # than consulting a later global value while it runs.
    job["playback_buffer_frames"] = 5
    srv.JOBS[job["job_id"]] = job
    frames = [(0, np.zeros((24, 32, 3), dtype=np.uint8)),
              (1, np.zeros((24, 32, 3), dtype=np.uint8))]
    predictor = FakeVideoPredictor()
    monkeypatch.setattr(srv, "_estimate_total", lambda job: 2)
    monkeypatch.setattr(srv, "_job_frames", lambda job: frames)
    build_kwargs = {}

    def fake_build_video_predictor(**kwargs):
        build_kwargs.update(kwargs)
        return predictor

    monkeypatch.setattr(srv, "build_video_predictor", fake_build_video_predictor)
    monkeypatch.setattr(srv, "BANK", FakeBank())

    srv._run_video_job(job["job_id"])

    assert srv.JOBS[job["job_id"]]["status"] == "done"
    assert srv.JOBS[job["job_id"]]["processed_frames"] == 2
    assert build_kwargs == {
        "device": srv.DEVICE,
        "hf_model": srv.MODEL_CONFIG["model"],
        "mask_memory": 3,
    }
    # the seed box reached the predictor
    assert list(predictor.seed[2]) == [2.0, 3.0, 14.0, 15.0]

    assert os.path.exists(tmp_path / job["job_id"] / "run.json")
    # Browser SVG is authoritative; duplicate annotated PNGs are off by
    # default, while the compatibility frame route falls back to raw PNGs.
    assert not os.path.exists(
        tmp_path / job["job_id"] / "frames" / "0000.png"
    )
    assert not os.path.exists(
        tmp_path / job["job_id"] / "frames" / "0001.png"
    )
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
    assert run["header"]["model"] == srv.MODEL_CONFIG
    assert run["header"]["playback_buffer_frames"] == 5
    assert run["header"]["timings"]["source_decode_seconds"] >= 0
    assert run["header"]["timings"]["model_prepare_seconds"] >= 0
    assert run["header"]["timings"]["propagation_and_publish_seconds"] >= 0
    assert run["header"]["timings"]["provisional_decision_seconds"] >= 0
    assert run["header"]["timings"]["pipeline_fps"] > 0
    assert run["header"]["timings"]["total_seconds"] >= 0
    assert run["decision"]["verdict"] == "RUNTIME_RULE_NOT_LOCKED"
    assert run["decision"]["confirmed"] is False
    assert (
        run["decision"]["confirmation_contract"]
        == "quality_gated_temporal_rule"
    )
    assert run["decision"]["track_confirmation"]["confirmed"] is False
    assert run["decision"]["track_confirmation"]["latched"] is False
    assert (
        run["decision"]["track_confirmation"]["verdict"]
        == "RUNTIME_RULE_NOT_LOCKED"
    )
    assert run["decision"]["track_confirmation"][
        "confirmed_observation_indices"
    ] == []
    assert run["decision"]["rule"] == {
        "threshold": srv.VIDEO_RULE.threshold,
        "window_observations": srv.VIDEO_RULE.window_observations,
        "min_hits": srv.VIDEO_RULE.min_hits,
    }
    assert srv.JOBS[job["job_id"]]["video_decision"] == run["decision"]
    assert srv.JOBS[job["job_id"]]["provisional_decision"] is None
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
    assert "model" not in payload["header"]
    assert payload["header"]["playback_buffer_frames"] == 5
    assert payload["header"]["timings"] == {
        "pipeline_fps": run["header"]["timings"]["pipeline_fps"],
        "total_seconds": run["header"]["timings"]["total_seconds"],
    }
    assert payload["raw_frame_urls"] == [
        f"/api/video/jobs/{job['job_id']}/raw-frames/0",
        f"/api/video/jobs/{job['job_id']}/raw-frames/1",
    ]
    assert client.get(payload["raw_frame_urls"][0]).status_code == 200
    assert client.get(payload["frame_urls"][0]).status_code == 200


def test_run_video_job_promotes_matching_prefix_to_canonical_final(
    monkeypatch, tmp_path, srv
):
    job = _job(tmp_path, job_id="livefinal")
    rule = type(srv.VIDEO_RULE)(
        threshold=0.5, window_observations=3, min_hits=2
    )
    provenance = {
        "runtime_ready": True,
        "min_video_observations": 3,
        "min_bbox_longest_side": 1,
        "min_largest_component_fraction": 0.5,
    }
    job["_video_rule"] = rule
    job["_video_rule_provenance"] = provenance
    srv.JOBS[job["job_id"]] = job
    frames = [
        (index, np.zeros((24, 32, 3), dtype=np.uint8))
        for index in range(4)
    ]
    records = []
    for index in range(4):
        record = _matched_record(index)
        record["quality"] = {
            "bbox_longest_side": 10,
            "largest_component_fraction": 1.0,
        }
        records.append(record)

    def fake_segment_and_match(
        _frames, _seed_box, _bank, _predictor, *, on_frame, **_kwargs
    ):
        for record, (_index, frame) in zip(records, frames):
            on_frame(record, frame)
        return records

    monkeypatch.setattr(srv, "_estimate_total", lambda _job: 4)
    monkeypatch.setattr(srv, "_job_frames", lambda _job: frames)
    monkeypatch.setattr(srv, "_get_video_predictor", lambda _config: object())
    monkeypatch.setattr(srv, "segment_and_match", fake_segment_and_match)

    srv._run_video_job(job["job_id"])

    retained = srv.JOBS[job["job_id"]]
    assert retained["status"] == "done"
    assert retained["provisional_decision"] is None
    assert retained["video_decision"]["confirmed"] is True
    assert retained["video_decision"]["confirmed_as_of_observation"] == 2
    assert retained["video_decision"]["first_confirmation_window"] == {
        "start_observation": 0,
        "end_observation": 2,
        "hits": 3,
    }

    client = TestClient(srv.app)
    final_progress = client.get(
        f"/api/video/jobs/{job['job_id']}/progress"
    ).json()
    assert final_progress["provisional_decision"] is None
    assert final_progress["decision"]["confirmed"] is True
    assert final_progress["decision"]["confirmed_as_of_observation"] == 2


def test_job_uses_and_reports_its_frozen_bank_snapshot(
    monkeypatch, tmp_path, srv
):
    class FrozenBank:
        def query(self, _mask):
            return 0.83, "MATCH_STRICT", (1, 2, 3)

    class LaterGlobalBank:
        def query(self, _mask):
            return 0.11, "NO_MATCH", (0, 0, 0)

    job = _job(tmp_path, job_id="frozen01")
    job["bank"] = {
        "id": "bank-at-submit",
        "name": "Bank At Submit",
        "sha256": "abc123",
        "strict": 0.7,
        "loose": 0.5,
        "video_rule": {**srv.VIDEO_RULE.__dict__},
    }
    job["_bank_runtime"] = FrozenBank()
    job["_video_rule"] = srv.VIDEO_RULE
    job["_video_rule_provenance"] = dict(srv.VIDEO_RULE_PROVENANCE)
    srv.JOBS[job["job_id"]] = job
    frames = [
        (0, np.zeros((24, 32, 3), dtype=np.uint8)),
        (1, np.zeros((24, 32, 3), dtype=np.uint8)),
    ]
    monkeypatch.setattr(srv, "_estimate_total", lambda _job: 2)
    monkeypatch.setattr(srv, "_job_frames", lambda _job: frames)
    monkeypatch.setattr(srv, "BANK", LaterGlobalBank())
    monkeypatch.setattr(
        srv, "build_video_predictor", lambda **_kwargs: FakeVideoPredictor()
    )

    srv._run_video_job(job["job_id"])

    assert srv.JOBS[job["job_id"]]["status"] == "done"
    run = json.load(open(tmp_path / job["job_id"] / "run.json"))
    assert run["header"]["bank"]["id"] == "bank-at-submit"
    assert run["header"]["bank"]["sha256"] == "abc123"
    assert run["frames"][0]["segments"][0]["score"] == 0.83
    assert "_bank_runtime" not in srv.JOBS[job["job_id"]]
    assert "_video_rule" not in srv.JOBS[job["job_id"]]
    assert "_video_rule_provenance" not in srv.JOBS[job["job_id"]]


def test_run_video_job_state_machine_error(monkeypatch, tmp_path, srv):
    job = _job(tmp_path)
    srv.JOBS[job["job_id"]] = job
    monkeypatch.setattr(srv, "_estimate_total", lambda job: 1)
    monkeypatch.setattr(srv, "build_video_predictor",
                        lambda **kwargs: FakeVideoPredictor())
    monkeypatch.setattr(
        srv,
        "_job_frames",
        lambda job: [(0, np.zeros((24, 32, 3), dtype=np.uint8))],
    )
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
    payload = r.json()
    _assert_public_nondisclosure(payload)
    job_id = payload["job_id"]
    assert srv.JOBS[job_id]["params"]["seed_box"] is None
    assert payload["playback_buffer_frames"] == srv.PLAYBACK_BUFFER_FRAMES
    assert (
        srv.JOBS[job_id]["playback_buffer_frames"]
        == srv.PLAYBACK_BUFFER_FRAMES
    )


def test_post_target_preset_is_exact_and_persisted_with_bound_bank(
    monkeypatch, tmp_path, srv
):
    monkeypatch.setattr(srv.JOB_QUEUE, "put", lambda _job_id: None)
    client = TestClient(srv.app)

    default_response = client.post(
        "/api/video/jobs",
        files={"video": ("drone.mp4", b"video", "video/mp4")},
    )
    assert default_response.status_code == 201
    default_payload = default_response.json()
    default_job = srv.JOBS[default_payload["job_id"]]
    assert default_payload["target_preset"] == "drone"
    assert default_job["target_preset"] == "drone"
    assert default_job["params"]["target_preset"] == "drone"
    assert default_job["bank"]["id"] == "shahed136"

    tank_response = client.post(
        "/api/video/jobs",
        data={"target_preset": "tank", "seed_box": "2,3,14,15"},
        files={"video": ("tank.mp4", b"video", "video/mp4")},
    )
    assert tank_response.status_code == 201
    tank_payload = tank_response.json()
    tank_job = srv.JOBS[tank_payload["job_id"]]
    assert tank_payload["target_preset"] == "tank"
    assert tank_payload["bank"]["id"] == "t72_v1"
    assert tank_job["target_preset"] == "tank"
    assert tank_job["bank"]["id"] == "t72_v1"

    invalid = client.post(
        "/api/video/jobs",
        data={"target_preset": "armor"},
        files={"video": ("clip.mp4", b"video", "video/mp4")},
    )
    assert invalid.status_code == 400
    assert "exactly 'drone' or 'tank'" in invalid.json()["detail"]


def test_post_runtime_failure_does_not_echo_internal_exception(monkeypatch, srv):
    def fail_runtime(_target_preset):
        raise RuntimeError(
            "google/owlv2-base-patch16-ensemble missing at /private/model/cache"
        )

    monkeypatch.setattr(srv, "_runtime_for_target_preset_locked", fail_runtime)
    response = TestClient(srv.app).post(
        "/api/video/jobs",
        data={"target_preset": "tank"},
        files={"video": ("tank.mp4", b"video", "video/mp4")},
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "selected target preset is unavailable"}
    assert "owlv2" not in response.text.lower()
    assert "/private/model/cache" not in response.text


def test_upload_persistence_uses_bounded_reads(srv):
    content = b"0123456789"

    class Upload:
        def __init__(self):
            self.source = io.BytesIO(content)
            self.read_sizes = []

        async def read(self, size=-1):
            self.read_sizes.append(size)
            return self.source.read(size)

    upload = Upload()
    destination = io.BytesIO()
    written = asyncio.run(
        srv._persist_upload(upload, destination, chunk_size=4)
    )

    assert written == len(content)
    assert destination.getvalue() == content
    assert upload.read_sizes == [4, 4, 4, 4]


def test_upload_persistence_enforces_total_byte_limit(srv):
    class Upload:
        def __init__(self):
            self.source = io.BytesIO(b"0123456789")

        async def read(self, size=-1):
            return self.source.read(size)

    with pytest.raises(ValueError, match="exceeds 8 byte limit"):
        asyncio.run(
            srv._persist_upload(
                Upload(), io.BytesIO(), chunk_size=4, max_bytes=8
            )
        )


def test_predictor_weights_are_cached_by_model_config(monkeypatch, srv):
    built = []

    def build(**kwargs):
        built.append(kwargs)
        return object()

    monkeypatch.setattr(srv, "build_video_predictor", build)
    first = srv._get_video_predictor(srv.MODEL_CONFIG)
    second = srv._get_video_predictor(dict(srv.MODEL_CONFIG))

    assert first is second
    assert len(built) == 1


def test_preflight_rejects_aggregate_decoded_pixels_before_materializing(
    monkeypatch, tmp_path, srv
):
    job = _job(tmp_path, job_id="pixels01")
    job["params"]["max_long_side"] = 1024
    monkeypatch.setattr(srv, "MAX_JOB_DECODED_PIXELS", 1024 * 1024)
    with pytest.raises(RuntimeError, match="decoded pixel budget"):
        srv._preflight_decoded_frame_budget(job, 2)


def test_post_seed_box_auto_keyword_maps_to_none(tmp_path, srv):
    client = TestClient(srv.app)
    r = client.post("/api/video/jobs",
                    data={"seed_box": "auto"},
                    files={"video": ("clip.mp4", b"video", "video/mp4")})
    assert r.status_code < 400
    assert srv.JOBS[r.json()["job_id"]]["params"]["seed_box"] is None


def test_post_manual_seed_box_and_frame_are_queued(tmp_path, srv):
    client = TestClient(srv.app)
    r = client.post(
        "/api/video/jobs",
        data={"seed_box": "445,165,531,235", "seed_frame": "7"},
        files={"video": ("clip.mp4", b"video", "video/mp4")},
    )
    assert r.status_code < 400
    params = srv.JOBS[r.json()["job_id"]]["params"]
    assert params["seed_box"] == [445.0, 165.0, 531.0, 235.0]
    assert params["seed_frame"] == 7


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
        return {
            "selected": True,
            "rank": 2,
            "proposal": proposals[1],
            "records": None,
            "summary": selection_summary,
            "candidates": candidate_summaries,
            "requires_full_run": True,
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
        "target_preset": "drone",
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


def test_run_video_job_single_auto_candidate_full_runs_selected_track(
    monkeypatch, tmp_path, srv
):
    job = _job(tmp_path, job_id="autoone1")
    job["params"]["seed_box"] = None
    srv.JOBS[job["job_id"]] = job
    frames = [
        (0, np.zeros((24, 32, 3), dtype=np.uint8)),
        (1, np.zeros((24, 32, 3), dtype=np.uint8)),
    ]
    proposal = {"row": 0, "box": [4, 5, 16, 17], "confidence": 0.4}
    monkeypatch.setattr(srv, "_estimate_total", lambda job: 2)
    monkeypatch.setattr(srv, "_job_frames", lambda job: frames)
    monkeypatch.setattr(
        srv, "build_video_predictor", lambda **kwargs: FakeVideoPredictor()
    )
    monkeypatch.setattr(srv, "BANK", FakeBank())
    monkeypatch.setattr(srv, "propose_seed_box", lambda frames: [proposal])

    def fake_select(frames_arg, proposals_arg, bank, predictor, **kwargs):
        assert kwargs.get("on_frame") is None
        return {
            "selected": True,
            "rank": 1,
            "proposal": proposal,
            "records": None,
            "summary": {"support_floor_4_of_7": -1.0},
            "candidates": [{"rank": 1}],
            "requires_full_run": True,
        }

    monkeypatch.setattr(srv, "select_seed_candidate", fake_select)
    srv._run_video_job(job["job_id"])

    assert srv.JOBS[job["job_id"]]["status"] == "done"
    assert srv.JOBS[job["job_id"]]["processed_frames"] == 2
    assert srv.JOBS[job["job_id"]]["seed"]["candidate_count"] == 1
    assert os.path.exists(
        tmp_path / job["job_id"] / "raw_frames" / "0000.png"
    )


def test_run_video_job_auto_seed_no_candidates_errors(monkeypatch, tmp_path, srv):
    job = _job(tmp_path, job_id="auto0000")
    job["params"]["seed_box"] = None
    srv.JOBS[job["job_id"]] = job
    monkeypatch.setattr(srv, "_estimate_total", lambda job: 1)
    monkeypatch.setattr(
        srv,
        "_job_frames",
        lambda job: [(0, np.zeros((24, 32, 3), dtype=np.uint8))],
    )
    monkeypatch.setattr(srv, "propose_seed_box", lambda frames: [])

    srv._run_video_job(job["job_id"])
    assert srv.JOBS[job["job_id"]]["status"] == "error"
    assert "auto-seed" in srv.JOBS[job["job_id"]]["error"]


def test_run_video_job_auto_seed_abstention_skips_full_propagation(
    monkeypatch, tmp_path, srv
):
    job = _job(tmp_path, job_id="abstain1")
    job["params"]["seed_box"] = None
    srv.JOBS[job["job_id"]] = job
    frames = [(0, np.zeros((24, 32, 3), dtype=np.uint8))]
    monkeypatch.setattr(srv, "_estimate_total", lambda _job: 1)
    monkeypatch.setattr(srv, "_job_frames", lambda _job: frames)
    monkeypatch.setattr(
        srv,
        "propose_seed_box",
        lambda _frames: [
            {"row": 0, "box": [2, 3, 14, 15], "confidence": 0.5}
        ],
    )
    monkeypatch.setattr(
        srv, "build_video_predictor", lambda **_kwargs: FakeVideoPredictor()
    )
    monkeypatch.setattr(
        srv,
        "select_seed_candidate",
        lambda *_args, **_kwargs: {
            "selected": False,
            "reason": "no_candidate_met_safe_support",
        },
    )
    monkeypatch.setattr(
        srv,
        "segment_and_match",
        lambda *_args, **_kwargs: pytest.fail(
            "abstention must not start a full SAM pass"
        ),
    )

    srv._run_video_job(job["job_id"])

    assert srv.JOBS[job["job_id"]]["status"] == "error"
    assert "auto-seed abstained" in srv.JOBS[job["job_id"]]["error"]


def test_tank_auto_seed_uses_owlv2_once_and_skips_motion_hdc_preview(
    monkeypatch, tmp_path, srv
):
    job = _job(tmp_path, job_id="tankauto")
    job["target_preset"] = "tank"
    job["params"]["target_preset"] = "tank"
    job["params"]["seed_box"] = None
    job["bank"] = {"id": "t72_v1", "name": "T72 V1"}
    srv.JOBS[job["job_id"]] = job
    frames = [
        (0, np.zeros((24, 32, 3), dtype=np.uint8)),
        (1, np.zeros((24, 32, 3), dtype=np.uint8)),
    ]
    monkeypatch.setattr(srv, "_estimate_total", lambda _job: 2)
    monkeypatch.setattr(srv, "_job_frames", lambda _job: frames)
    monkeypatch.setattr(srv, "BANK", FakeBank())
    monkeypatch.setattr(
        srv, "build_video_predictor", lambda **_kwargs: FakeVideoPredictor()
    )
    monkeypatch.setattr(
        srv,
        "propose_seed_box",
        lambda _frames: pytest.fail("tank mode must not use motion proposals"),
    )
    monkeypatch.setattr(
        srv,
        "select_seed_candidate",
        lambda *_args, **_kwargs: pytest.fail(
            "tank mode must not use the flaky short HDC candidate gate"
        ),
    )
    semantic_calls = []

    def semantic_seed(frames_arg, *, device):
        semantic_calls.append((frames_arg, device))
        return [{
            "row": 0,
            "box": [4.0, 5.0, 18.0, 17.0],
            "confidence": 0.73,
            "threshold": 0.50,
            "label": "main battle tank",
            "model": "google/owlv2-base-patch16-ensemble",
        }]

    monkeypatch.setattr(srv, "propose_tank_seed", semantic_seed)

    srv._run_video_job(job["job_id"])

    retained = srv.JOBS[job["job_id"]]
    assert retained["status"] == "done"
    assert len(semantic_calls) == 1
    assert retained["seed"] == {
        "mode": "auto",
        "target_preset": "tank",
        "strategy": "owlv2_semantic",
        "row": 0,
        "box": [4.0, 5.0, 18.0, 17.0],
        "confidence": 0.73,
        "confidence_threshold": 0.50,
        "label": "main battle tank",
        "detector_model": "google/owlv2-base-patch16-ensemble",
        "detector_revision": None,
        "candidate_count": 1,
    }
    run = json.load(open(tmp_path / job["job_id"] / "run.json"))
    assert run["header"]["target_preset"] == "tank"
    assert run["header"]["bank"]["id"] == "t72_v1"
    assert run["decision"]["target_preset"] == "tank"
    status = TestClient(srv.app).get(
        f"/api/video/jobs/{job['job_id']}"
    ).json()
    assert status["target_preset"] == "tank"
    progress = TestClient(srv.app).get(
        f"/api/video/jobs/{job['job_id']}/progress"
    ).json()
    assert progress["target_preset"] == "tank"
    assert progress["header"]["target_preset"] == "tank"


def test_tank_auto_seed_abstains_below_semantic_gate(
    monkeypatch, tmp_path, srv
):
    job = _job(tmp_path, job_id="tanknone")
    job["target_preset"] = "tank"
    job["params"]["target_preset"] = "tank"
    job["params"]["seed_box"] = None
    srv.JOBS[job["job_id"]] = job
    monkeypatch.setattr(srv, "_estimate_total", lambda _job: 1)
    monkeypatch.setattr(
        srv,
        "_job_frames",
        lambda _job: [(0, np.zeros((24, 32, 3), dtype=np.uint8))],
    )
    monkeypatch.setattr(srv, "propose_tank_seed", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        srv,
        "segment_and_match",
        lambda *_args, **_kwargs: pytest.fail(
            "semantic abstention must not start SAM propagation"
        ),
    )

    srv._run_video_job(job["job_id"])

    assert srv.JOBS[job["job_id"]]["status"] == "error"
    assert "confidence 0.50" in srv.JOBS[job["job_id"]]["error"]
    assert "manual seed_box" in srv.JOBS[job["job_id"]]["error"]


def test_manual_tank_seed_bypasses_both_auto_seeders(
    monkeypatch, tmp_path, srv
):
    job = _job(tmp_path, job_id="tankman1")
    job["target_preset"] = "tank"
    job["params"]["target_preset"] = "tank"
    srv.JOBS[job["job_id"]] = job
    frames = [(0, np.zeros((24, 32, 3), dtype=np.uint8))]
    monkeypatch.setattr(srv, "_estimate_total", lambda _job: 1)
    monkeypatch.setattr(srv, "_job_frames", lambda _job: frames)
    monkeypatch.setattr(srv, "BANK", FakeBank())
    monkeypatch.setattr(
        srv, "build_video_predictor", lambda **_kwargs: FakeVideoPredictor()
    )
    monkeypatch.setattr(
        srv,
        "propose_seed_box",
        lambda _frames: pytest.fail("manual seed must bypass motion"),
    )
    monkeypatch.setattr(
        srv,
        "propose_tank_seed",
        lambda *_args, **_kwargs: pytest.fail("manual seed must bypass OWLv2"),
    )

    srv._run_video_job(job["job_id"])

    assert srv.JOBS[job["job_id"]]["status"] == "done"
    assert srv.JOBS[job["job_id"]]["seed"]["mode"] == "manual"
    assert srv.JOBS[job["job_id"]]["seed"]["target_preset"] == "tank"


def test_post_rejects_malformed_seed_box(tmp_path, srv):
    client = TestClient(srv.app)
    r = client.post("/api/video/jobs",
                    data={"seed_box": "1,2,3"},
                    files={"video": ("clip.mp4", b"video", "video/mp4")})
    assert r.status_code == 400
    assert "seed_box" in r.json()["detail"]


@pytest.mark.parametrize(
    "field,value,detail",
    [
        ("seed_box", "NaN,0,10,10", "finite"),
        ("seed_box", "10,10,5,5", "x2>x1"),
        ("fps", "NaN", "finite positive"),
        ("fps", "0", "finite positive"),
        ("max_frames", "0", "max_frames"),
        ("start", "NaN", "finite non-negative"),
    ],
)
def test_post_rejects_unsafe_numeric_parameters(
    tmp_path, srv, field, value, detail
):
    response = TestClient(srv.app).post(
        "/api/video/jobs",
        data={field: value},
        files={"video": ("clip.mp4", b"video", "video/mp4")},
    )
    assert response.status_code == 400
    assert detail in response.json()["detail"]


def test_queue_capacity_is_reserved_during_upload(monkeypatch, srv):
    srv.MAX_QUEUED_JOBS = 1
    entered = asyncio.Event()
    release = asyncio.Event()

    async def blocked_upload(_upload, _destination, **_kwargs):
        entered.set()
        await release.wait()
        return 1

    class Upload:
        filename = "clip.mp4"

    monkeypatch.setattr(srv, "_persist_upload", blocked_upload)

    async def exercise():
        first = asyncio.create_task(
            srv.create_video_job(
                video=Upload(),
                frames_dir=None,
                target_preset="drone",
                seed_box="2,3,14,15",
                seed_frame=0,
                fps=None,
                max_long_side=1024,
                max_frames=None,
                start=None,
                end=None,
            )
        )
        await entered.wait()
        with pytest.raises(srv.HTTPException) as caught:
            await srv.create_video_job(
                video=Upload(),
                frames_dir=None,
                target_preset="drone",
                seed_box="2,3,14,15",
                seed_frame=0,
                fps=None,
                max_long_side=1024,
                max_frames=None,
                start=None,
                end=None,
            )
        assert caught.value.status_code == 429
        release.set()
        await first

    asyncio.run(exercise())
    assert srv.PENDING_UPLOADS == 0


def test_bank_activation_is_rejected_while_upload_slot_is_reserved(
    monkeypatch, tmp_path, srv
):
    monkeypatch.setattr(srv, "ENABLE_DEV_BANK_API", True)
    target = tmp_path / "bank.npz"
    target.write_bytes(b"placeholder")
    monkeypatch.setattr(srv.paths, "resolve_bank_path", lambda _bank: str(target))
    srv.PENDING_UPLOADS = 1

    with pytest.raises(srv.HTTPException) as caught:
        asyncio.run(srv.activate_bank(bank="anything"))

    assert caught.value.status_code == 409
    assert "uploads or jobs" in caught.value.detail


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


def test_run_artifact_lease_finishes_before_concurrent_delete(
    monkeypatch, tmp_path, srv
):
    job = _job(tmp_path, "lease123")
    job.update(status="done")
    run_path = tmp_path / "lease123" / "run.json"
    run_path.write_text('{"header": {}, "frames": []}')
    srv.JOBS[job["job_id"]] = job
    read_entered = threading.Event()
    release_read = threading.Event()
    delete_finished = threading.Event()
    result = {}
    original_load = srv.json.load

    def blocking_load(handle):
        read_entered.set()
        assert release_read.wait(2)
        return original_load(handle)

    monkeypatch.setattr(srv.json, "load", blocking_load)

    reader = threading.Thread(
        target=lambda: result.setdefault("run", srv.get_video_run("lease123"))
    )
    deleter = threading.Thread(
        target=lambda: (
            srv.delete_video_job("lease123"),
            delete_finished.set(),
        )
    )
    reader.start()
    assert read_entered.wait(2)
    deleter.start()
    assert not delete_finished.wait(0.05)
    release_read.set()
    reader.join(timeout=2)
    deleter.join(timeout=2)

    assert result["run"]["frames"] == []
    assert delete_finished.is_set()
    assert not run_path.exists()
