# Design: Real-video ingestion for the end-to-end temporal pipeline

**Date:** 2026-06-20 · **Branch:** `northstar-vision` · **Status:** Converged (rev 3) — ready to build

## Problem

`track_video.py` runs the full temporal path (motion ROIs → full-frame SAM → HDC bank → VSA `TrackManager`) but **only on `synth_video.py`'s synthetic scenarios**. There is no way to run the real pipeline over real footage or an arbitrary frame sequence, and no way for a UI to drive it. This is the long-standing open loop: the pipeline can't ingest real video.

Goal: feed the **existing** detection/tracking pipeline real pixels — a video file or a directory of frames — emit annotated output + per-frame JSON, and expose it over HTTP as an **async job API** so a UI can drive it. Quality-first, offline (no live/real-time requirement).

## Non-goals (explicitly out of scope)

- **No UI work.** Claude-design owns UI polish. This spec delivers the CLI engine + the HTTP endpoint contract for the UI to ground on — nothing visual.
- **No throughput optimization.** No discovery beats, no ROI-cropped SAM, no frame-skip-for-speed. SAM runs **full-frame on every processed frame** — highest fidelity, and it honors **LD-1** (every bank query is a clean full-frame silhouette). Processing is offline/batched; minutes-per-clip is acceptable.
- **No changes to the matching core** (`hdc.py`, `normalize_mask`, `SEED`, `bank.npz`) or the tracker logic. We add an input front end, annotation rendering, a job layer, and a small `detect.py` generator-construction split only.
- **No dataset acquisition / labeling / validation-gate work** (separate effort, deferred).

## Invariants honored

- **LD-1:** only full-frame SAM silhouettes reach `Bank.query`. Motion ROIs remain location/timing only. The filled-ROI A/B (`server.py:_explain_ab`) stays quarantined as an ablation — it is **never** included in video-job output and never becomes track evidence.
- Device via `detect.pick_device()`; SAM via the new generator-construction split (below); MPS float64 monkeypatch via `import detect`.
- Shape-only matching; no color/texture/background leak.
- **Single shared SAM model** in the server process. **All** SAM execution — the existing `/api/detect` + `/api/track/frame` handlers *and* the new video worker — is serialized under one `GEN_LOCK`. Video jobs additionally run one-at-a-time on a single worker thread.

## Architecture

```
INPUT SOURCE (new)                    SHARED ENGINE (existing core + light refactor)
  --scenario NAME ┐
  --frames-dir DIR├─▶ frames: iterable[(H,W,3) uint8] ─▶ process_sequence():   (W,H from 1st frame)
  --video PATH    ┘                                        motion → full-frame SAM → Bank.query → TrackManager
                                                         ─▶ run.json (per-frame segments/tracks via shared serializer)
                                                         ─▶ annotated PNGs ─▶ optional MP4
        ▲                                                         ▲
  CLI (track_video.py)                                   SERVER JOB LAYER (server.py, new)
                                          POST /api/video/jobs ─▶ single worker thread ─▶ same process_sequence()
                                          (all SAM calls, old + new, serialized by GEN_LOCK)
```

### Components

**0. SAM generator-construction split (`detect.py` — small refactor).**
Today `build_sam(device, pred_iou, stability)` couples checkpoint load + generator construction. Split into:
- `build_sam_model(device)` → loads the ViT-B model once (the expensive part).
- `make_mask_generator(model, pred_iou, stability)` → wraps a loaded model in a `SamAutomaticMaskGenerator` (cheap).
- `build_sam(...)` stays as a convenience wrapper (`make_mask_generator(build_sam_model(device), ...)`) so the CLI and existing callers are unchanged.
This lets the server load the model **once** and build a **per-job** generator with per-job `pred_iou/stability` (quality knob) without reloading the checkpoint. All generators share the one model, so `GEN_LOCK` must guard every `.generate()` call.

**1. Frame sources (`framesource.py` — new, torch-free).** Yields `(index, rgb_ndarray)`:
- `frames_from_dir(path)` — sorted image files (natural/zero-padded sort), PIL → RGB ndarray, skips non-images.
- `frames_from_video(path, fps=None, start=None, end=None, max_frames=None)` — decode via `cv2.VideoCapture` (existing dep), sample at `fps` (default native), honor time window + cap, BGR→RGB. Clear error if unopenable.
- `maybe_resize(frame, max_long_side)` — optional downscale so the **long side** ≤ `max_long_side`. **Default 1024** (SAM resizes long side to 1024 internally; larger wastes compute, no quality gain). Frames already ≤ 1024 are left untouched. Documented far-target caveat: SAM's 1024 cap bounds far-target resolution regardless (tiling out of scope).
- **Uniform dimensions (required):** `(W,H)` is derived from the **first processed frame** (after resize). Every subsequent frame must match; a differing frame is resized to the first frame's size (with a warning) — because `MotionProposer` keeps a same-shape running background (`motion.py:25-31`) and `TrackManager` normalizes by fixed `W,H` (`temporal.py:39-51`).
- Pure parts (sort, fps→index sampling, resize math, uniform-size enforcement) are unit-testable without cv2/torch.

**2. Canonical SAM step (`sam_segments` — replaces `_sam_detections`).** `sam_segments(gen, bank, frame)` runs full-frame SAM and, **while the mask is in hand**, returns canonical **segment records**: `{bbox:[x,y,w,h], area, score, verdict, pose:[y,p,r], polygon:[[x,y]...]}` (polygon computed once via `_mask_polygon`; the raw mask is not retained past this step). The `TrackManager` input is then *derived* from these records: `TemporalDetection(tuple(r["bbox"]), r["area"], "sam", score=r["score"], verdict=r["verdict"], pose=tuple(r["pose"]))`. So SAM runs once per frame, polygon is computed once, and serialization never re-runs SAM.

**3. Shared per-frame engine (`process_sequence` — refactor of `track_video.py`).** Extract the current per-frame body into `process_sequence(frames, gen, bank, on_frame=callback)` so synthetic, CLI-real, and server paths share **one** loop. It derives `(W,H)` from the first frame and constructs `TrackManager(W, H)` from it — **fixes the hardcoded `TrackManager(1280, 720)` bug**. Preserves the **two-update-per-frame** order (motion dets, then SAM-derived dets — `track_video.py:62-66`). It **owns a per-run `history` dict** (`track_id → recent centers`, capped at the last 30, mirroring `server.py:277-282`) and updates it each frame. The `on_frame(index, frame_rgb, motion_boxes, seg_records, tracks, history)` callback lets the CLI render PNGs and the server stream progress without the engine knowing about HTTP or disk.

**4. Shared output serializer (`trackio.py` — new, pure).** `serialize_frame(index, motion_boxes, seg_records, tracks, history)` turns a processed frame into the canonical JSON row, used by both CLI `run.json` and the server `/run` endpoint, with **exact fields**:
- `segments[]`: the `seg_records` from step 2 verbatim — `{bbox, area, score, verdict, pose, polygon}`. **No `explain`, no `mask`** (LD-1 quarantine).
- `tracks[]`: `{id, state, bbox:[x,y,w,h], evidence, hits, score_best, verdict_best, path:[[x,y]...]}` where `path` comes from the run `history` dict — mirrors `server.py:284-288`.
- `motion[]`: `[[x,y,w,h]...]`, `confirmed`: int.

`_mask_polygon` (currently in `server.py:163-190`) is **extracted into `trackio.py`** (pure, cv2-optional) and imported by both `server.py` and `sam_segments` — so the engine/serializer never import from `server.py` (which would trigger server-side model load at import).

**5. Annotation renderer (`annotate.py` — new, small).** Per frame, draw motion boxes (thin), SAM segment boxes color-coded by verdict (green=strict, amber=loose, grey=reject), confirmed/tentative track boxes + IDs + recent path polyline. Reuse `detect.py` `COLORS`. Returns a PIL image → PNG.

**6. `track_video.py` CLI (extended).** New flags: `--frames-dir`, `--video` (alongside `--scenario`); `--fps`, `--start`, `--end`, `--max-frames`, `--max-long-side`; `--pred-iou`/`--stability` (expose the hardcoded 0.88/0.92); `--out-dir` (default `track_video_out/`). Exactly one input source required.

**7. Server job layer (`server.py` — new endpoints + single-worker runner).**
- `JOBS` registry guarded by `JOBS_LOCK`; one daemon **worker thread** consuming a queue (jobs strictly serialized).
- `GEN_LOCK` wraps every SAM `.generate()` — in the worker **and** in the existing `_segments()` (`server.py:193-217`) — so a running job can't race the per-frame endpoints. (No deadlock risk: the worker acquires `GEN_LOCK` only around each `.generate()` call, not for the whole job, and never holds `JOBS_LOCK` while waiting on `GEN_LOCK`.)
- Per job: save upload to a temp file, build a per-job generator from the shared model (`make_mask_generator`), run `process_sequence`, write `frames/` + `run.json` into a per-job dir under a served static root, update `processed_frames/total_frames/status` via the `on_frame` callback.
- **Bounded intake:** if active+queued jobs ≥ `MAX_QUEUED_JOBS` (default 4), `POST` is rejected with `429` **before** the upload is saved.
- **Retention:** keep at most `MAX_RETAINED_JOBS` (default 10) finished jobs; evict oldest finished job (delete its dir) when exceeded — never evicts `queued|running`. Temp upload deleted on completion/error.
- **`DELETE /api/video/jobs/{id}`** is allowed only for `done|error` jobs (removes job + artifacts); returns `409` for `queued|running` (no mid-write deletion; cancellation is out of scope for v1).
- **`frames_dir` source over HTTP is disabled by default**; enabled only if the path is under an allowlisted root (env-configured). File upload is the default UI path.

### Output

Into `--out-dir` (CLI) or the per-job dir (server):
- `run.json` — `{header:{source, frame_count, width, height, sam:{pred_iou,stability}, device}, frames:[<serializer rows>]}`.
- `frames/NNNN.png` — zero-padded annotated frames.
- `out.mp4` — optional, assembled if `ffmpeg` on PATH: `ffmpeg -y -framerate <out_fps> -i frames/%04d.png -c:v libx264 -pix_fmt yuv420p out.mp4`. `out_fps` = the processing `--fps` if set, else the source video's native FPS when known, else `6`. Graceful skip + note if `ffmpeg` absent.

## HTTP endpoint contract (the deliverable for Claude-design)

All JSON unless noted. Existing endpoints (`/api/state`, `/api/detect`, `/api/track/start`, `/api/track/frame`) unchanged. New:

- **`POST /api/video/jobs`** — `multipart/form-data`: `video` (file) **or** `frames_dir` (allowlisted server path; off by default); optional `fps`, `max_long_side`, `pred_iou`, `stability`, `max_frames`, `start`, `end`.
  → `201 {"job_id":"ab12cd34","status":"queued"}`
- **`GET /api/video/jobs`** → `{"jobs":[{job_id,status,created,source,total_frames,processed_frames}]}`
- **`GET /api/video/jobs/{job_id}`** → `{job_id, status:"queued"|"running"|"done"|"error", processed_frames, total_frames, width, height, sam:{pred_iou,stability}, error?}`
- **`GET /api/video/jobs/{job_id}/run`** → `{header:{...}, frames:[{index, motion:[[x,y,w,h]], segments:[{bbox,area,score,verdict,pose,polygon}], tracks:[{id,state,bbox,evidence,hits,score_best,verdict_best,path}], confirmed:int}], frame_urls:["/api/video/jobs/{id}/frames/0",...]}` (404 until `done`).
- **`GET /api/video/jobs/{job_id}/frames/{n}`** → annotated PNG (`image/png`).
- **`DELETE /api/video/jobs/{job_id}`** → `204` for `done|error` (removes job + artifacts); `409` for `queued|running`.
- `POST` returns `429` when active+queued ≥ `MAX_QUEUED_JOBS`.

UI notes: poll-based status (jobs take minutes); `segments[]`/`tracks[]` mirror `/api/track/frame` (minus `explain`) so existing console rendering transfers; verdict ∈ `MATCH_STRICT|MATCH_LOOSE|REJECT`.

## Error handling

- Unopenable video / empty frames-dir / no-or-multiple input flags / non-allowlisted `frames_dir` → clear `ap.error`/`ValueError`/HTTP 400 with the offending path.
- Corrupt/undecodable frame → skip with warning, continue.
- Frame size mismatch → resize-to-first with a warning.
- Missing `bank.npz` / SAM checkpoint → existing load errors surface as-is.
- `ffmpeg` absent → skip MP4, keep PNGs + JSON, note it.
- Job failure → status `error` + message; worker survives for the next job; temp upload cleaned up.

## Testing

Repo pattern (pure helpers unit-tested, no SAM/torch in CI):
- `tests/test_framesource.py` — frames-dir natural sort, fps→index sampling, time-window + max-frames, long-side resize math, uniform-size enforcement, non-image skip (pure math factored out; cv2 paths guarded).
- `tests/test_trackio.py` — serializer emits exact segment/track fields, omits `explain`, polygon shape; header well-formed.
- `tests/test_process_sequence.py` — with `gen`/`bank` mocked (no SAM): verifies `(W,H)` is taken from the first frame (the `TrackManager` dim fix), the motion-then-SAM two-update order, and `on_frame` invocation per frame.
- `tests/test_annotate.py` — drawing yields an image of expected size with the right box count for a synthetic detection set.
- `tests/test_video_jobs.py` — job-registry state machine (queued→running→done/error), retention eviction, param parsing, with `process_sequence` mocked.
- Integration (manual, like existing gates): `--scenario` regression still works; `--frames-dir` over dumped synthetic PNGs runs end to end; `POST /api/video/jobs` with a tiny clip reaches `done` and `/run` returns well-formed JSON.

## Acceptance

- `uv run python track_video.py --video clip.mp4 --out-dir out/` runs the real pipeline end to end → `run.json` + annotated frames (+ mp4 if ffmpeg). `--frames-dir DIR` likewise.
- Existing `--scenario` behavior unchanged (regression-safe).
- `process_sequence` derives `(W,H)` from the first frame; no hardcoded `1280×720`.
- SAM runs full-frame every frame (LD-1 preserved); matching core untouched; `explain`/filled-ROI A/B excluded from video output.
- All SAM execution serialized under `GEN_LOCK`; video jobs serialized on one worker; registry bounded by retention + `DELETE`.
- Server exposes the endpoint contract above with the documented `/run` shapes, so Claude-design can build UI against it.
