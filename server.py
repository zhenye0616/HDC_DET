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
import io
import os
import uuid

import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, UploadFile, Form, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles

CONSOLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "console")

import detect  # noqa: F401  (applies the SAM-on-MPS float64 monkeypatch + build_sam)
from hdc import Bank, STRICT_THRESHOLD, LOOSE_THRESHOLD, CANON, DIM, GAMMA
from motion import MotionProposer
from temporal import TrackManager, TemporalDetection
from evalcore import MIN_AREA, MAX_FRAC

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"[server] loading bank + SAM (device={DEVICE}) ...")
BANK = Bank.load("bank.npz")
# lenient SAM defaults are friendlier for fog / low-contrast / small targets
GEN = detect.build_sam(DEVICE, pred_iou=0.86, stability=0.9)
print("[server] ready -> http://127.0.0.1:7799")

app = FastAPI(title="SILHOUETTE-MATCH backend")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

SESSIONS = {}   # session id -> {"motion","tracker","history","frame"}


def _read_image(upload_bytes):
    img = Image.open(io.BytesIO(upload_bytes)).convert("RGB")
    return np.asarray(img), img.size  # (H,W,3), (W,H)


def _mask_polygon(mask, max_pts=48):
    """Boundary polygon for a boolean mask. Uses cv2 if present, else a coarse
    column-extent hull as a graceful fallback. Returns [[x,y],...] (downsampled)."""
    try:
        import cv2
        m = (mask.astype(np.uint8)) * 255
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return []
        c = max(cnts, key=cv2.contourArea)
        eps = 0.01 * cv2.arcLength(c, True)
        c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(c) > max_pts:
            c = c[:: max(1, len(c) // max_pts)]
        return [[int(x), int(y)] for x, y in c]
    except Exception:
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            return []
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        top, bot = [], []
        step = max(1, (x1 - x0) // max_pts)
        for x in range(x0, x1 + 1, step):
            col = np.nonzero(mask[:, x])[0]
            if len(col):
                top.append([x, int(col.min())])
                bot.append([x, int(col.max())])
        return top + bot[::-1]


def _segments(arr):
    """Real SAM -> HDC for every qualifying segment of one frame."""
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
        out.append({
            "bbox": [x, y, w, h], "area": area,
            "score": round(float(score), 4), "verdict": verdict,
            "pose": [round(float(p), 1) for p in pose],
            "polygon": _mask_polygon(m["segmentation"]),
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


# ---- serve the console itself (so http://127.0.0.1:7799/ just works) ----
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
