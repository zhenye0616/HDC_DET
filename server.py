"""HTTP backend for the SILHOUETTE-MATCH web console.

Wraps the REAL pipeline modules (no fabricated results):
  motion.MotionProposer   -> stage 1 (frame-difference ROIs)
  detect.build_sam + SAM  -> stage 2 (class-agnostic segments)
  hdc.Bank                -> stage 3 (strict / loose / reject + pose)
  temporal.TrackManager   -> stage 4 (tentative -> confirmed tracks)

This is the same code paths as detect.py / track_video.py, exposed over JSON so
the browser console can stream per-frame, per-stage output.

Run:  uv run python server.py        (serves on http://127.0.0.1:7799)
Then open "Drone Detection Console.dc.html" and upload a video.

Endpoints
  GET  /api/state                 -> device + bank metadata
  POST /api/detect   (image)      -> SAM segments + HDC verdicts for one frame
  POST /api/track/start           -> {session}
  POST /api/track/frame (image)   -> motion + segments + live tracks for one frame
"""
import base64
import csv
import io
import os
import queue
import shutil
import tempfile
import threading
import time
import uuid

import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, Form, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles

HERE = os.path.dirname(os.path.abspath(__file__))
CONSOLE = os.path.join(HERE, "console")
RENDERS = os.path.join(HERE, "renders")

import detect  # noqa: F401  (applies the SAM-on-MPS float64 monkeypatch + build_sam)
from hdc import (Bank, normalize_mask, STRICT_THRESHOLD, LOOSE_THRESHOLD,
                 CANON, DIM, GAMMA)
from motion import MotionProposer
from temporal import TrackManager, TemporalDetection
from evalcore import MIN_AREA, MAX_FRAC
from annotate import render_frame
from framesource import (frames_from_dir, frames_from_video, sampled_indices,
                         sorted_image_paths, video_info)
from pipeline import process_sequence
from trackio import _mask_polygon, serialize_frame

DEVICE = detect.pick_device()
GEN_LOCK = threading.Lock()

print(f"[server] loading bank + SAM (device={DEVICE}) ...")
if os.environ.get("HDC_DET_LIGHT_IMPORT") == "1":
    BANK = None
    SAM_MODEL = None
    GEN = None
else:
    BANK = Bank.load("bank.npz")
    SAM_MODEL = detect.build_sam_model(DEVICE)
    # lenient SAM defaults are friendlier for fog / low-contrast / small targets
    GEN = detect.make_mask_generator(SAM_MODEL, pred_iou=0.86, stability=0.9)
print("[server] ready -> http://127.0.0.1:7799")

# ---- HDC "explain" plumbing: make the shape->number signal chain legible ----
def _load_pose2file():
    """(yaw,pitch,roll) -> render filename, from renders/manifest.csv. Poses
    are unique on the grid, so this is a clean bijection regardless of the
    empty-mask skips in build_bank.py (which is why we key on pose, not index)."""
    m, path = {}, os.path.join(RENDERS, "manifest.csv")
    if not os.path.exists(path):
        return m
    with open(path) as f:
        for r in csv.DictReader(f):
            m[(round(float(r["yaw_deg"])), round(float(r["pitch_deg"])),
               round(float(r["roll_deg"])))] = r["filename"]
    return m


POSE2FILE = _load_pose2file()
_CANON_CACHE = {}   # render filename -> (CANON,CANON) bool canonical bitmap


def _verdict(score):
    if score >= STRICT_THRESHOLD:
        return "MATCH_STRICT"
    if score >= LOOSE_THRESHOLD:
        return "MATCH_LOOSE"
    return "REJECT"


def _bitmap_png_url(bitmap):
    """(CANON,CANON) bool -> light-on-transparent PNG data URL for the console."""
    rgba = np.zeros((CANON, CANON, 4), np.uint8)
    rgba[bitmap] = (201, 212, 227, 255)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _canonical_bitmap(mask):
    """normalize_mask's 64x64 binary canvas (pre-L2) as bool, or None."""
    v = normalize_mask(mask)
    return None if v is None else (v.reshape(CANON, CANON) > 0)


def _matched_canonical(pose):
    """(CANON,CANON) bool of the bank render at `pose`, via renders/. Cached."""
    fn = POSE2FILE.get((round(float(pose[0])), round(float(pose[1])),
                        round(float(pose[2]))))
    if fn is None:
        return None
    if fn not in _CANON_CACHE:
        alpha = np.asarray(Image.open(os.path.join(RENDERS, fn))
                           .getchannel("A")) > 127
        _CANON_CACHE[fn] = _canonical_bitmap(alpha)
    return _CANON_CACHE[fn]


def explain_mask(mask):
    """Run the SHARED HDC path (normalize_mask -> RFF encode -> cosine vs bank)
    on one mask and return a legible breakdown: score/verdict/pose/bank_index,
    the input canonical 64x64 (data URL), the matched bank canonical (data URL),
    and a sampled hypervector preview. None for an empty mask."""
    v = normalize_mask(mask)
    if v is None:
        return None
    h = BANK.encoder.encode(v)[0]                      # (DIM,) unit hypervector
    sims = BANK.M @ h
    i = int(np.argmax(sims))
    score = float(sims[i])
    matched = _matched_canonical(BANK.poses[i])
    step = max(1, DIM // 48)
    return {
        "score": round(score, 4), "verdict": _verdict(score),
        "pose": [round(float(p), 1) for p in BANK.poses[i]], "bank_index": i,
        "canonical_png": _bitmap_png_url(v.reshape(CANON, CANON) > 0),
        "matched_png": None if matched is None else _bitmap_png_url(matched),
        "hv_preview": [round(float(x), 4) for x in h[::step][:48]],
    }


def _filled_roi_mask(bbox, shape):
    """No-SAM baseline: the bbox as a solid rectangle mask over the SAME region
    (no segmentation). shape = (H, W)."""
    # seam: add an "otsu" input mode here later without changing explain JSON.
    x, y, w, h = bbox
    m = np.zeros(shape, dtype=bool)
    m[max(0, y):y + h, max(0, x):x + w] = True
    return m


def _explain_ab(seg_mask, bbox, shape):
    """SAM vs no-SAM (filled ROI) A/B, both through the identical HDC path."""
    sam = explain_mask(seg_mask)
    nosam = explain_mask(_filled_roi_mask(bbox, shape))
    if nosam is not None:
        nosam = dict(nosam, mode="filled_roi")
    delta = None if not (sam and nosam) else round(sam["score"] - nosam["score"], 4)
    return {"sam": sam, "no_sam": nosam, "delta_score": delta}


app = FastAPI(title="SILHOUETTE-MATCH backend")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

SESSIONS = {}   # session id -> {"motion","tracker","history","frame"}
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


def _read_image(upload_bytes):
    img = Image.open(io.BytesIO(upload_bytes)).convert("RGB")
    return np.asarray(img), img.size  # (H,W,3), (W,H)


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
        gen = detect.make_mask_generator(
            SAM_MODEL, pred_iou=job["params"]["pred_iou"],
            stability=job["params"]["stability"],
            points_per_side=job["params"].get("points_per_side", 32))
        frames = _job_frames(job)

        def on_frame(index, frame_rgb, motion_boxes, seg_records, tracks, history):
            h, w = frame_rgb.shape[:2]
            frame_no = len(rows)
            img = render_frame(frame_rgb, motion_boxes, seg_records, tracks, history)
            img.save(os.path.join(job["dir"], "frames", f"{frame_no:04d}.png"))
            rows.append(serialize_frame(index, motion_boxes, seg_records,
                                        tracks, history))
            _set_job(job_id, processed_frames=len(rows), width=w, height=h)

        process_sequence(frames, gen, BANK, on_frame=on_frame,
                         generate_lock=GEN_LOCK,
                         sam_every=job["params"].get("sam_every", 1))
        width = height = None
        with JOBS_LOCK:
            current = JOBS.get(job_id, {})
            width, height = current.get("width"), current.get("height")
        run = {
            "header": {
                "source": job["source"],
                "frame_count": len(rows),
                "width": width,
                "height": height,
                "sam": {"pred_iou": job["params"]["pred_iou"],
                        "stability": job["params"]["stability"]},
                "device": DEVICE,
            },
            "frames": rows,
        }
        with open(os.path.join(job["dir"], "run.json"), "w") as f:
            import json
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


def _segments(arr):
    """Real SAM -> HDC for every qualifying segment of one frame."""
    with GEN_LOCK:
        masks = GEN.generate(arr)
    fa = arr.shape[0] * arr.shape[1]
    out = []
    for m in masks:
        area = int(m["area"])
        if area < MIN_AREA or area > MAX_FRAC * fa:
            continue
        q = BANK.query(m["segmentation"])
        if q is None:
            continue
        score, verdict, pose = q
        x, y, w, h = [int(v) for v in m["bbox"]]
        explain = None if verdict == "REJECT" else _explain_ab(
            m["segmentation"], (x, y, w, h), arr.shape[:2])
        out.append({
            "bbox": [x, y, w, h], "area": area,
            "score": round(float(score), 4), "verdict": verdict,
            "pose": [round(float(p), 1) for p in pose],
            "polygon": _mask_polygon(m["segmentation"]),
            "explain": explain,
        })
    out.sort(key=lambda r: -r["score"])
    return out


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


@app.post("/api/detect")
async def detect_one(image: UploadFile = File(...)):
    arr, (w, h) = _read_image(await image.read())
    segs = _segments(arr)
    return {"width": w, "height": h, "motion": [], "segments": segs, "tracks": []}


@app.post("/api/track/start")
def track_start():
    sid = uuid.uuid4().hex[:8]
    SESSIONS[sid] = {"motion": MotionProposer(), "tracker": None,
                     "history": {}, "frame": 0}
    return {"session": sid}


@app.post("/api/track/frame")
async def track_frame(frame: UploadFile = File(...),
                      session: str = Form(None), index: int = Form(0)):
    arr, (w, h) = _read_image(await frame.read())
    sess = SESSIONS.get(session)
    if sess is None:
        sess = {"motion": MotionProposer(), "tracker": None, "history": {}, "frame": 0}
        if session:
            SESSIONS[session] = sess
    if sess["tracker"] is None:
        sess["tracker"] = TrackManager(w, h)
    tm = sess["tracker"]
    i = int(index)

    # stage 1: motion ROIs, fed to tracker as motion-stage proposals
    motion_boxes = sess["motion"].update(arr)
    tm.update([TemporalDetection(b, b[2] * b[3], "motion") for b in motion_boxes], i)

    # stage 2 + 3: SAM segments -> HDC, fed to tracker as evidence
    segs = _segments(arr)
    dets = [TemporalDetection(tuple(s["bbox"]), s["area"], "sam",
                              score=s["score"], verdict=s["verdict"],
                              pose=tuple(s["pose"])) for s in segs]
    tracks = tm.update(dets, i)

    # stage 4: track paths (server keeps a short center history per id)
    hist = sess["history"]
    out_tracks = []
    for t in tracks:
        hist.setdefault(t.id, []).append([int(t.center[0]), int(t.center[1])])
        hist[t.id] = hist[t.id][-30:]
        x, y, bw, bh = [int(v) for v in t.bbox]
        out_tracks.append({
            "id": t.id, "state": t.state, "bbox": [x, y, bw, bh],
            "evidence": t.evidence, "hits": t.hits,
            "score_best": None if t.score_best is None else round(float(t.score_best), 4),
            "verdict_best": t.verdict_best, "path": hist[t.id],
        })

    return JSONResponse({
        "index": i, "width": w, "height": h,
        "motion": [list(b) for b in motion_boxes],
        "segments": segs, "tracks": out_tracks,
    })


@app.post("/api/video/jobs")
async def create_video_job(video: UploadFile = File(None),
                           frames_dir: str = Form(None),
                           fps: float = Form(None),
                           max_long_side: int = Form(1024),
                           pred_iou: float = Form(0.86),
                           stability: float = Form(0.9),
                           points_per_side: int = Form(32),
                           sam_every: int = Form(1),
                           motion_assist: bool = Form(False),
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

    job = {
        "job_id": job_id,
        "status": "queued",
        "created": time.time(),
        "source": source,
        "processed_frames": 0,
        "total_frames": None,
        "width": None,
        "height": None,
        "sam": {"pred_iou": pred_iou, "stability": stability},
        "params": {
            "fps": fps,
            "max_long_side": max_long_side,
            "pred_iou": pred_iou,
            "stability": stability,
            "points_per_side": points_per_side,
            "sam_every": sam_every,
            "motion_assist": motion_assist,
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
        import json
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
# v3 is the current Claude-design console (SILHOUETTE-MATCH redesign: two-stage
# detect -> HDC-identify, hands-free demo, HDC identification panel as the hero),
# built against the same /api/video/jobs contract. v2 stays at /v2, v1 at /v1.
@app.get("/")
def index():
    return FileResponse(os.path.join(CONSOLE, "Drone Detection Console v3.dc.html"),
                        media_type="text/html")


@app.get("/v2")
def index_v2():
    return FileResponse(os.path.join(CONSOLE, "Drone Detection Console v2.dc.html"),
                        media_type="text/html")


@app.get("/v1")
def index_v1():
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
