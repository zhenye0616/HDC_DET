# HDC_Det Backend — Endpoint Contract

**For:** UI development (Claude design grounds on this). **Server:** `uv run python server.py` → `http://127.0.0.1:7799` (also serves the console at `/`). CORS open. All bodies JSON unless noted.

**Verdict enum (everywhere):** `"MATCH_STRICT"` (score ≥ 0.78) · `"MATCH_LOOSE"` (≥ 0.48) · `"REJECT"`. Colors used by the console: strict = green, loose = amber, reject = grey.

**Shared object shapes** (used across endpoints):

```jsonc
// segment — one SAM silhouette scored against the bank
{
  "bbox":   [x, y, w, h],          // ints, pixels
  "area":   1234,                  // int, mask pixel area
  "score":  0.83,                  // float, best cosine vs bank
  "verdict":"MATCH_STRICT",        // enum above
  "pose":   [yaw, pitch, roll],    // floats, best-match bank pose (deg)
  "polygon":[[x,y], ...],          // mask outline (downsampled)
  "explain": { ... } | null        // ONLY on /api/detect & /api/track/frame; NEVER on video /run (LD-1)
}

// track — a temporal track from the VSA TrackManager
{
  "id":           7,
  "state":        "confirmed" | "tentative",
  "bbox":         [x, y, w, h],
  "evidence":     3,               // SAM loose/strict hits (≥3 ⇒ confirmed)
  "hits":         5,               // kinematic associations (any stage)
  "score_best":   0.81 | null,
  "verdict_best": "MATCH_LOOSE" | null,
  "path":         [[x,y], ...]     // recent track-center history (≤30 pts)
}

// motion — frame-difference ROI boxes (location/timing only; never matched)
[ [x, y, w, h], ... ]
```

---

## Existing endpoints (unchanged)

### `GET /api/state`
Server + bank metadata (for headers, the bank explorer, threshold lines).
```jsonc
{
  "device": "mps",
  "bank": {
    "airframes": [{ "id":"shahed136", "name":"Shahed-136", "views":3744, "active":true }],
    "total_views": 3744,
    "dim": 10240, "gamma": 2.0, "canon": 64,
    "strict": 0.78, "loose": 0.48,
    "grid": { "yaw":{"n":24,"step":15}, "pitch":{"n":13,"step":15,"min":-90,"max":90}, "roll":{"n":12,"step":30} }
  }
}
```

### `POST /api/detect`  — single image, stateless (spatial only)
Request: `multipart/form-data` — `image` (file).
```jsonc
{ "width": 1024, "height": 576, "motion": [], "segments": [ <segment>, ... ], "tracks": [] }
```
`segments[].explain` is present here (the SAM-vs-filled-box A/B ablation). Sorted by score desc.

### `POST /api/track/start` — open a live tracking session
```jsonc
{ "session": "ab12cd34" }
```

### `POST /api/track/frame` — one live frame into a session (spatial + temporal)
Request: `multipart/form-data` — `frame` (file), `session` (string), `index` (int).
```jsonc
{ "index": 3, "width": 1024, "height": 576,
  "motion": <motion>, "segments": [ <segment w/ explain>, ... ], "tracks": [ <track>, ... ] }
```
Note: this is the slow path (full-frame SAM per call, ~seconds). For whole clips use the video job API below.

---

## Video job API (new — async, for whole-clip processing)

Whole-clip processing is **offline/batched** (full-frame SAM per frame → minutes per clip). Model: submit a job → poll status → fetch the annotated run. Jobs are **serialized** (one worker); intake capped at `MAX_QUEUED_JOBS` (4); finished jobs retained up to `MAX_RETAINED_JOBS` (10, oldest evicted).

### `POST /api/video/jobs` — submit a clip
Request: `multipart/form-data`:
- `video` (file) **— or —** `frames_dir` (server path; disabled unless under an allowlisted root).
- Optional: `fps`, `max_long_side` (default 1024), `pred_iou`, `stability`, `max_frames`, `start`, `end`.
```jsonc
// 201
{ "job_id": "ab12cd34", "status": "queued" }
// 429 if active+queued ≥ MAX_QUEUED_JOBS
```

### `GET /api/video/jobs` — list
```jsonc
{ "jobs": [ { "job_id":"ab12cd34", "status":"running", "created":<ts>,
             "source":"video", "total_frames":40, "processed_frames":12 }, ... ] }
```

### `GET /api/video/jobs/{job_id}` — status (poll this)
```jsonc
{ "job_id":"ab12cd34", "status":"queued"|"running"|"done"|"error",
  "processed_frames":12, "total_frames":40, "width":1024, "height":576,
  "sam":{"pred_iou":0.88,"stability":0.92}, "error": null }
```

### `GET /api/video/jobs/{job_id}/run` — full result (404 until `done`)
```jsonc
{
  "header": { "source":{...}, "frame_count":40, "width":1024, "height":576,
              "sam":{"pred_iou":0.88,"stability":0.92}, "device":"mps" },
  "frames": [
    { "index":0, "motion":<motion>,
      "segments":[ <segment WITHOUT explain> ],   // LD-1: video output never carries explain
      "tracks":[ <track> ], "confirmed": 1 },
    ...
  ],
  "frame_urls": [ "/api/video/jobs/ab12cd34/frames/0", ... ]
}
```

### `GET /api/video/jobs/{job_id}/frames/{n}` — annotated frame
Returns `image/png` (frame `n`, with motion/segment/track overlays drawn).

### `DELETE /api/video/jobs/{job_id}`
`204` for `done|error` (removes job + artifacts); `409` for `queued|running` (no mid-write deletion; cancellation not in v1).

---

## UI grounding notes
- **Two detection surfaces:** `/api/detect` (drag one image) and the **video job API** (upload a clip → poll → scrub the annotated run). The live `/api/track/*` path exists but is slow; prefer jobs for clips.
- `segments[]` / `tracks[]` shapes are **identical** between the live path and `/run`, except video `/run` segments omit `explain` — so the existing console overlay code transfers directly.
- Poll `GET /api/video/jobs/{id}` for a progress bar (`processed_frames/total_frames`); fetch `/run` once `status==="done"`; render frames via `frame_urls` or `/frames/{n}`.
- Track confirmation: a track is `confirmed` once `evidence ≥ 3` SAM loose/strict hits; render confirmed vs tentative differently (solid vs dashed).
