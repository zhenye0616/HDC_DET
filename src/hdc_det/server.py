"""HTTP backend for the SILHOUETTE-MATCH web console.

Single runtime path after seed selection:
  video frames -> one seed box -> SAM2 propagation -> HDC silhouette matching
  -> locked video decision + same-track identity confirmation latch

Auto mode verifies up to three motion proposals through that same SAM/HDC
path and renders the winning track. Manual mode runs the supplied box once.

Run:  uv run python server.py        (serves on http://127.0.0.1:7799)
Then open "Drone Detection Console.dc.html" and upload a video.

Endpoints
  GET  /api/state                 -> device + bank metadata
  POST /api/video/jobs            -> motion-guided SAM2 video job
"""
import os
import queue
import shutil
import json
import tempfile
import threading
import time
import uuid

from fastapi import FastAPI, UploadFile, Form, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from hdc_det import paths

HERE = os.path.dirname(os.path.abspath(__file__))
CONSOLE = paths.CONSOLE_DIR

from hdc_det.hdc import Bank, STRICT_THRESHOLD, LOOSE_THRESHOLD, CANON, DIM, GAMMA
from hdc_det.annotate import render_frame
from hdc_det.autoselect import select_seed_candidate
from hdc_det.framesource import (frames_from_dir, frames_from_video, sampled_indices,
                         sorted_image_paths, video_info)
from hdc_det.pipeline import build_video_predictor, segment_and_match
from hdc_det.seedbox import propose_seed_box
from hdc_det.runtime_device import pick_device
from hdc_det.trackio import serialize_frame
from hdc_det.video_goal import (
    enforce_runtime_rule_gate,
    load_runtime_rule,
    runtime_video_decision,
)

DEVICE = pick_device()
GEN_LOCK = threading.Lock()

print(f"[server] loading bank (device={DEVICE}) ...")
if os.environ.get("HDC_DET_LIGHT_IMPORT") == "1":
    BANK = None
else:
    BANK = Bank.load(paths.BANK_PATH)
VIDEO_RULE, VIDEO_RULE_PROVENANCE = load_runtime_rule(
    os.environ.get("HDC_VIDEO_RULE_PATH", paths.VIDEO_RULE_PATH),
    fallback_threshold=LOOSE_THRESHOLD,
    bank_path=paths.BANK_PATH,
)
print("[server] ready -> http://127.0.0.1:7799")


app = FastAPI(title="SILHOUETTE-MATCH backend")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

JOBS = {}
JOBS_LOCK = threading.Lock()
JOB_QUEUE = queue.Queue()
MAX_QUEUED_JOBS = int(os.environ.get("HDC_DET_MAX_QUEUED_JOBS", "4"))
MAX_RETAINED_JOBS = int(os.environ.get("HDC_DET_MAX_RETAINED_JOBS", "10"))
VIDEO_ROOT = os.environ.get(
    "HDC_DET_VIDEO_ROOT",
    os.path.join(tempfile.gettempdir(), "hdc_det_video_jobs"),
)
FRAMES_DIR_ALLOWLIST = [
    os.path.realpath(p)
    for p in os.environ.get("HDC_DET_FRAMES_DIR_ROOTS", "").split(os.pathsep)
    if p
]
os.makedirs(VIDEO_ROOT, exist_ok=True)


def _job_summary(job):
    src = job["source"]
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "phase": job.get("phase"),
        "created": job["created"],
        # contract: list/status `source` is a string ("video"|"frames_dir");
        # the full {type, ...} object lives only in the /run header.
        "source": src.get("type", "video") if isinstance(src, dict) else src,
        "total_frames": job.get("total_frames"),
        "processed_frames": job.get("processed_frames", 0),
        # exposed live so the console can play accumulated frames mid-job
        "width": job.get("width"),
        "height": job.get("height"),
        # manual box or the auto-seeder's pick ({mode, row, box[, confidence]})
        "seed": job.get("seed"),
        "video_decision": job.get("video_decision"),
    }


def _active_or_queued_count():
    return sum(1 for j in JOBS.values()
               if j["status"] in ("queued", "running"))


def _allowed_frames_dir(path):
    if not FRAMES_DIR_ALLOWLIST:
        return False
    real = os.path.realpath(path)
    for root in FRAMES_DIR_ALLOWLIST:
        if real == root or real.startswith(root + os.sep):
            return True
    return False


def _delete_path(path):
    if not path:
        return
    if os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)
    else:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


def _evict_finished_jobs():
    to_delete = []
    with JOBS_LOCK:
        finished = [j for j in JOBS.values()
                    if j["status"] in ("done", "error")]
        finished.sort(key=lambda j: j["created"])
        extra = max(0, len(finished) - MAX_RETAINED_JOBS)
        for job in finished[:extra]:
            JOBS.pop(job["job_id"], None)
            to_delete.append(job.get("dir"))
            to_delete.append(job.get("upload_path"))
    for path in to_delete:
        _delete_path(path)


def _estimate_total(job):
    p = job["params"]
    if job["source"]["type"] == "frames_dir":
        return len(sorted_image_paths(job["source"]["path"]))
    info = video_info(job["upload_path"])
    return len(sampled_indices(info["frame_count"], info["fps"] or 1.0,
                               fps=p.get("fps"), start=p.get("start"),
                               end=p.get("end"),
                               max_frames=p.get("max_frames")))


def _job_frames(job):
    p = job["params"]
    if job["source"]["type"] == "frames_dir":
        return frames_from_dir(job["source"]["path"],
                               max_long_side=p["max_long_side"])
    return frames_from_video(job["upload_path"], fps=p.get("fps"),
                             start=p.get("start"), end=p.get("end"),
                             max_frames=p.get("max_frames"),
                             max_long_side=p["max_long_side"])


def _set_job(job_id, **fields):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is not None:
            job.update(fields)


def _coerce_seed_box(value):
    """Parse a seed box into [x1, y1, x2, y2] floats, or None for auto-seed.

    Accepts a JSON array, a comma-separated string, or an already-parsed
    list/tuple of four numbers. None, "" and "auto" select the camcomp
    auto-seeder (seedbox.propose_seed_box picks the box at job run time).
    Rejects anything else without four finite corners.
    """
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        if s == "" or s.lower() == "auto":
            return None
        try:
            value = json.loads(s)
        except (ValueError, TypeError):
            value = [p for p in s.replace(",", " ").split() if p]
    try:
        box = [float(v) for v in value]
    except (TypeError, ValueError):
        raise ValueError("seed_box must be four numbers x1,y1,x2,y2")
    if len(box) != 4:
        raise ValueError("seed_box must have four values x1,y1,x2,y2")
    return box


def _source_frame(frame_by_source, record):
    """Resolve a pipeline record to its sampled RGB frame."""
    source_index = int(record["index"])
    frame_rgb = frame_by_source.get(source_index)
    if frame_rgb is None:
        raise RuntimeError(
            f"SAM record references missing source frame {source_index}"
        )
    return frame_rgb


def _write_frame_artifacts(
    job_dir, frame_no, frame_rgb, record, *, include_raw
):
    """Write the mutable overlay and, on first pass, immutable raw frame."""
    render_frame(frame_rgb, record).save(
        os.path.join(job_dir, "frames", f"{frame_no:04d}.png")
    )
    if include_raw:
        Image.fromarray(frame_rgb).save(
            os.path.join(job_dir, "raw_frames", f"{frame_no:04d}.png")
        )


def _run_video_job(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return
        job["status"] = "running"
    rows = []
    try:
        total = _estimate_total(job)
        _set_job(job_id, total_frames=total)
        os.makedirs(os.path.join(job["dir"], "frames"), exist_ok=True)
        os.makedirs(os.path.join(job["dir"], "raw_frames"), exist_ok=True)
        frames = list(_job_frames(job))
        frame_by_source = {int(index): rgb for index, rgb in frames}
        seed_box = job["params"]["seed_box"]
        seed_frame = job["params"].get("seed_frame", 0)
        predictor = build_video_predictor(device=DEVICE)

        def on_frame(record, frame_rgb):
            h, w = frame_rgb.shape[:2]
            frame_no = len(rows)
            _write_frame_artifacts(
                job["dir"], frame_no, frame_rgb, record, include_raw=True
            )
            rows.append(serialize_frame(record))
            _set_job(job_id, processed_frames=len(rows), width=w, height=h)

        if seed_box is None:
            proposals = propose_seed_box(frames)
            if not proposals:
                raise RuntimeError(
                    "auto-seed found no moving-object candidate; "
                    "supply a manual seed_box")
            _set_job(
                job_id,
                phase="selecting_seed",
                seed={
                    "mode": "auto",
                    "strategy": "topk_sam_hdc",
                    "status": "evaluating",
                    "candidate_count": len(proposals),
                },
            )
            selection = select_seed_candidate(
                frames,
                proposals,
                BANK,
                predictor,
                generate_lock=GEN_LOCK,
            )
            top = selection["proposal"]
            seed_box, seed_frame = top["box"], top["row"]
            seed = {
                "mode": "auto",
                "strategy": "topk_sam_hdc",
                "row": seed_frame,
                "box": seed_box,
                "confidence": top["confidence"],
                "candidate_rank": selection["rank"],
                "candidate_count": len(proposals),
                "selection": selection["summary"],
                "candidates": selection["candidates"],
            }
            records = selection["records"]
            _set_job(job_id, seed=seed, phase="rendering_selected_track",
                     total_frames=len(records))
            for record in records:
                on_frame(record, _source_frame(frame_by_source, record))
        else:
            seed = {"mode": "manual", "row": seed_frame, "box": seed_box}
            _set_job(job_id, seed=seed, phase="propagating")
            records = segment_and_match(
                frames,
                seed_box,
                BANK,
                predictor,
                seed_frame=seed_frame,
                on_frame=on_frame,
                generate_lock=GEN_LOCK,
            )
        decision = runtime_video_decision(
            records,
            VIDEO_RULE,
            min_video_observations=VIDEO_RULE_PROVENANCE[
                "min_video_observations"
            ],
            min_bbox_longest_side=VIDEO_RULE_PROVENANCE[
                "min_bbox_longest_side"
            ],
            min_largest_component_fraction=VIDEO_RULE_PROVENANCE[
                "min_largest_component_fraction"
            ],
        )
        enforce_runtime_rule_gate(
            decision,
            runtime_ready=VIDEO_RULE_PROVENANCE.get("runtime_ready", False),
        )
        decision["sampling"] = {
            "fps": job["params"].get("fps"),
            "required_fps": VIDEO_RULE_PROVENANCE.get("sampling_fps"),
        }
        decision["rule_provenance"] = VIDEO_RULE_PROVENANCE
        confirmed_indices = set(
            decision["track_confirmation"]["confirmed_observation_indices"]
        )
        for observation_index, record in enumerate(records):
            record["track_confirmed"] = observation_index in confirmed_indices
        # Candidate scoring renders provisional per-frame verdicts.  Once the
        # temporal state is known, rewrite the lightweight PNG overlays so a
        # weak HDC recheck cannot visually erase a live confirmed SAM track.
        rows = []
        for frame_no, record in enumerate(records):
            _write_frame_artifacts(
                job["dir"],
                frame_no,
                _source_frame(frame_by_source, record),
                record,
                include_raw=False,
            )
            rows.append(serialize_frame(record))
        with JOBS_LOCK:
            current = JOBS.get(job_id, {})
            width, height = current.get("width"), current.get("height")
        run = {
            "header": {
                "source": job["source"],
                "frame_count": len(rows),
                "width": width,
                "height": height,
                "device": DEVICE,
                "seed": seed,
                "sampling_fps": job["params"].get("fps"),
            },
            "decision": decision,
            "frames": rows,
        }
        with open(os.path.join(job["dir"], "run.json"), "w") as f:
            json.dump(run, f, indent=1)
        _set_job(
            job_id,
            status="done",
            phase="done",
            processed_frames=len(rows),
            total_frames=len(rows),
            video_decision=decision,
        )
    except Exception as e:
        _set_job(job_id, status="error", phase="error", error=str(e))
    finally:
        _delete_path(job.get("upload_path"))
        _evict_finished_jobs()


def _worker_loop():
    while True:
        job_id = JOB_QUEUE.get()
        try:
            _run_video_job(job_id)
        finally:
            JOB_QUEUE.task_done()


WORKER = threading.Thread(target=_worker_loop, daemon=True)
WORKER.start()


@app.get("/api/state")
def state():
    return {
        "device": DEVICE,
        "bank": {
            "airframes": [{"id": "shahed136", "name": "Shahed-136",
                           "views": int(BANK.M.shape[0]), "active": True}],
            "total_views": int(BANK.M.shape[0]),
            "dim": int(DIM), "gamma": float(GAMMA), "canon": int(CANON),
            "strict": float(STRICT_THRESHOLD), "loose": float(LOOSE_THRESHOLD),
            "video_rule": {
                **VIDEO_RULE.__dict__,
                "provenance": VIDEO_RULE_PROVENANCE,
            },
            "grid": {"yaw": {"n": 24, "step": 15},
                     "pitch": {"n": 13, "step": 15, "min": -90, "max": 90},
                     "roll": {"n": 12, "step": 30}},
        },
    }


@app.post("/api/video/jobs")
async def create_video_job(video: UploadFile = File(None),
                           frames_dir: str = Form(None),
                           seed_box: str = Form(None),
                           seed_frame: int = Form(0),
                           fps: float = Form(None),
                           max_long_side: int = Form(1024),
                           max_frames: int = Form(None),
                           start: float = Form(None),
                           end: float = Form(None)):
    if bool(video) == bool(frames_dir):
        raise HTTPException(status_code=400,
                            detail="provide exactly one of video or frames_dir")
    try:
        seed_box = _coerce_seed_box(seed_box)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    required_fps = VIDEO_RULE_PROVENANCE.get("sampling_fps")
    if required_fps is not None:
        if fps is None:
            fps = float(required_fps)
        elif abs(float(fps) - float(required_fps)) > 1e-9:
            raise HTTPException(
                status_code=400,
                detail=f"locked video rule requires fps={required_fps}",
            )
    with JOBS_LOCK:
        if _active_or_queued_count() >= MAX_QUEUED_JOBS:
            raise HTTPException(status_code=429, detail="video job queue is full")

    job_id = uuid.uuid4().hex[:8]
    job_dir = os.path.join(VIDEO_ROOT, job_id)
    os.makedirs(job_dir, exist_ok=True)
    upload_path = None
    if frames_dir:
        if not _allowed_frames_dir(frames_dir):
            _delete_path(job_dir)
            raise HTTPException(status_code=400,
                                detail="frames_dir is not allowlisted")
        source = {"type": "frames_dir", "path": os.path.realpath(frames_dir)}
    else:
        suffix = os.path.splitext(video.filename or "")[1] or ".video"
        fd, upload_path = tempfile.mkstemp(prefix=f"hdc_det_{job_id}_",
                                           suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(await video.read())
        except Exception:
            _delete_path(upload_path)
            _delete_path(job_dir)
            raise
        source = {"type": "video", "filename": video.filename}

    job = {
        "job_id": job_id,
        "status": "queued",
        "phase": "queued",
        "created": time.time(),
        "source": source,
        "processed_frames": 0,
        "total_frames": None,
        "width": None,
        "height": None,
        "params": {
            "seed_box": seed_box,
            "seed_frame": max(0, int(seed_frame or 0)),
            "fps": fps,
            "max_long_side": max_long_side,
            "max_frames": max_frames,
            "start": start,
            "end": end,
        },
        "dir": job_dir,
        "upload_path": upload_path,
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    JOB_QUEUE.put(job_id)
    return JSONResponse({"job_id": job_id, "status": "queued"}, status_code=201)


@app.get("/api/video/jobs")
def list_video_jobs():
    with JOBS_LOCK:
        jobs = sorted((_job_summary(j) for j in JOBS.values()),
                      key=lambda j: j["created"])
    return {"jobs": jobs}


@app.get("/api/video/jobs/{job_id}")
def get_video_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        out = {
            "job_id": job_id,
            "status": job["status"],
            "phase": job.get("phase"),
            "processed_frames": job.get("processed_frames", 0),
            "total_frames": job.get("total_frames"),
            "width": job.get("width"),
            "height": job.get("height"),
            # manual box or the auto-seeder's pick, once the job has started
            "seed": job.get("seed"),
        }
        if job.get("error"):
            out["error"] = job["error"]
    return out


@app.get("/api/video/jobs/{job_id}/run")
def get_video_run(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        if job["status"] != "done":
            raise HTTPException(status_code=404, detail="run not ready")
        run_path = os.path.join(job["dir"], "run.json")
    if not os.path.exists(run_path):
        raise HTTPException(status_code=404, detail="run not found")
    with open(run_path) as f:
        run = json.load(f)
    run["frame_urls"] = [
        f"/api/video/jobs/{job_id}/frames/{i}"
        for i in range(len(run.get("frames", [])))
    ]
    run["raw_frame_urls"] = [
        f"/api/video/jobs/{job_id}/raw-frames/{i}"
        for i in range(len(run.get("frames", [])))
    ]
    return run


@app.get("/api/video/jobs/{job_id}/frames/{n}")
def get_video_frame(job_id: str, n: int):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        # Served whenever the annotated PNG exists -- including mid-run -- so
        # the console can play accumulated frames live.
        path = os.path.join(job["dir"], "frames", f"{n:04d}.png")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="frame not found")
    return FileResponse(path, media_type="image/png")


@app.get("/api/video/jobs/{job_id}/raw-frames/{n}")
def get_raw_video_frame(job_id: str, n: int):
    """Serve the unannotated source frame used by the browser overlay."""
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        path = os.path.join(job["dir"], "raw_frames", f"{n:04d}.png")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="frame not found")
    return FileResponse(path, media_type="image/png")


@app.delete("/api/video/jobs/{job_id}", status_code=204)
def delete_video_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        if job["status"] in ("queued", "running"):
            raise HTTPException(status_code=409, detail="job is not finished")
        JOBS.pop(job_id, None)
    _delete_path(job.get("dir"))
    _delete_path(job.get("upload_path"))
    return Response(status_code=204)


# ---- serve the console itself (so http://127.0.0.1:7799/ just works) ----
# One canonical console UI backed by the SAM2-only video job contract.
@app.get("/")
def index():
    return FileResponse(os.path.join(CONSOLE, "Drone Detection Console.dc.html"),
                        media_type="text/html")


@app.get("/support.js")
def support_js():
    return FileResponse(os.path.join(CONSOLE, "support.js"),
                        media_type="text/javascript")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


# /assets/... (scene + silhouette thumbnails). Mounted last so /api/* and the
# routes above take precedence.
app.mount("/assets", StaticFiles(directory=os.path.join(CONSOLE, "assets")),
          name="assets")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=7799)
