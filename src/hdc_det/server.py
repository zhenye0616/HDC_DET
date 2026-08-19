"""HTTP backend for the SILHOUETTE-MATCH web console.

Single runtime path:
  video frames -> motion ROI tracker -> SAM2 box/point prompts
  -> HDC silhouette matching -> temporal tracking

Run:  uv run python server.py        (serves on http://127.0.0.1:7799)
Then open "Drone Detection Console.dc.html" and upload a video.

Endpoints
  GET  /api/state                 -> device + bank metadata
  POST /api/video/jobs            -> motion-guided SAM2 video job
"""
import math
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

HERE = os.path.dirname(os.path.abspath(__file__))
CONSOLE = os.path.join(HERE, "console")

from hdc import Bank, STRICT_THRESHOLD, LOOSE_THRESHOLD, CANON, DIM, GAMMA
from motion import (DEFAULT_ROI_EXPAND, SAM2_QUALITY_MOTION_KWARGS,
                    MotionROITracker)
from annotate import render_frame
from framesource import (frames_from_dir, frames_from_video, sampled_indices,
                         sorted_image_paths, video_info)
from point_match import PointMatcher
from pipeline import process_sequence
from runtime_device import pick_device
from sam2_guided import build_motion_guided_sam2
from trackio import serialize_frame

DEVICE = pick_device()
GEN_LOCK = threading.Lock()
POINT_MATCH_LOCK = threading.Lock()
POINT_MATCHER = None

print(f"[server] loading bank (device={DEVICE}) ...")
if os.environ.get("HDC_DET_LIGHT_IMPORT") == "1":
    BANK = None
else:
    BANK = Bank.load("bank.npz")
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
        "created": job["created"],
        # contract: list/status `source` is a string ("video"|"frames_dir");
        # the full {type, ...} object lives only in the /run header.
        "source": src.get("type", "video") if isinstance(src, dict) else src,
        "total_frames": job.get("total_frames"),
        "processed_frames": job.get("processed_frames", 0),
        # exposed live so the console can play accumulated frames mid-job
        "width": job.get("width"),
        "height": job.get("height"),
        "mode": job.get("mode", "sam2"),
        "sam": job.get("sam"),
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


def _coerce_roi_expand(value):
    v = DEFAULT_ROI_EXPAND if value is None else float(value)
    if not math.isfinite(v) or not (0.05 <= v <= 1.0):
        raise ValueError("roi_expand must be between 0.05 and 1.0")
    return v


def _motion_tracker_for_job(job):
    return MotionROITracker(
        **SAM2_QUALITY_MOTION_KWARGS,
        expand_frac=_coerce_roi_expand(job["params"].get("roi_expand")))


def _point_matcher():
    global POINT_MATCHER
    if BANK is None or not hasattr(BANK, "topk") or not hasattr(BANK, "poses"):
        return None
    with POINT_MATCH_LOCK:
        if POINT_MATCHER is None:
            render_dir = os.path.join(HERE, "renders")
            try:
                POINT_MATCHER = PointMatcher.from_render_dir(render_dir)
                print("[server] point matcher ready")
            except Exception as exc:
                print(f"[server] point matcher disabled: {exc}")
                POINT_MATCHER = False
        return None if POINT_MATCHER is False else POINT_MATCHER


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
        frames = _job_frames(job)
        motion_debugger = _motion_tracker_for_job(job)
        point_matcher = _point_matcher()
        gen = build_motion_guided_sam2(device=DEVICE)

        def on_frame(index, frame_rgb, motion_boxes, seg_records, tracks, history,
                     point_matches=None):
            h, w = frame_rgb.shape[:2]
            frame_no = len(rows)
            img = render_frame(frame_rgb, motion_boxes, seg_records, tracks, history)
            img.save(os.path.join(job["dir"], "frames", f"{frame_no:04d}.png"))
            row = serialize_frame(index, motion_boxes, seg_records, tracks, history)
            row["point_matches"] = list(point_matches or [])
            row["motion_debug"] = motion_debugger.last
            row["mode"] = "sam2"
            rows.append(row)
            _set_job(job_id, processed_frames=len(rows), width=w, height=h)

        process_sequence(frames, gen, BANK, on_frame=on_frame,
                         generate_lock=GEN_LOCK,
                         sam_every=job["params"].get("sam_every", 1),
                         motion=motion_debugger,
                         point_matcher=point_matcher)
        with JOBS_LOCK:
            current = JOBS.get(job_id, {})
            width, height = current.get("width"), current.get("height")
        run = {
            "header": {
                "source": job["source"],
                "frame_count": len(rows),
                "width": width,
                "height": height,
                "mode": "sam2",
                "sam": {
                    "backend": "sam2",
                    "sam_every": job["params"].get("sam_every", 1),
                    "roi_expand": _coerce_roi_expand(job["params"].get("roi_expand")),
                },
                "device": DEVICE,
            },
            "frames": rows,
        }
        with open(os.path.join(job["dir"], "run.json"), "w") as f:
            json.dump(run, f, indent=1)
        _set_job(job_id, status="done", processed_frames=len(rows),
                 total_frames=len(rows))
    except Exception as e:
        _set_job(job_id, status="error", error=str(e))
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
            "grid": {"yaw": {"n": 24, "step": 15},
                     "pitch": {"n": 13, "step": 15, "min": -90, "max": 90},
                     "roll": {"n": 12, "step": 30}},
        },
    }


@app.post("/api/video/jobs")
async def create_video_job(video: UploadFile = File(None),
                           frames_dir: str = Form(None),
                           fps: float = Form(None),
                           max_long_side: int = Form(1024),
                           sam_every: int = Form(1),
                           roi_expand: float = Form(DEFAULT_ROI_EXPAND),
                           max_frames: int = Form(None),
                           start: float = Form(None),
                           end: float = Form(None)):
    if bool(video) == bool(frames_dir):
        raise HTTPException(status_code=400,
                            detail="provide exactly one of video or frames_dir")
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

    try:
        roi_expand = _coerce_roi_expand(roi_expand)
    except ValueError as e:
        _delete_path(upload_path)
        _delete_path(job_dir)
        raise HTTPException(status_code=400, detail=str(e))
    sam_every = max(1, int(sam_every or 1))

    sam_meta = {
        "backend": "sam2",
        "sam_every": sam_every,
        "roi_expand": roi_expand,
    }
    job = {
        "job_id": job_id,
        "status": "queued",
        "created": time.time(),
        "source": source,
        "processed_frames": 0,
        "total_frames": None,
        "width": None,
        "height": None,
        "mode": "sam2",
        "sam": sam_meta,
        "params": {
            "fps": fps,
            "max_long_side": max_long_side,
            "sam_every": sam_every,
            "roi_expand": roi_expand,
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
            "processed_frames": job.get("processed_frames", 0),
            "total_frames": job.get("total_frames"),
            "width": job.get("width"),
            "height": job.get("height"),
            "mode": job.get("mode", "sam2"),
            "sam": job.get("sam"),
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
