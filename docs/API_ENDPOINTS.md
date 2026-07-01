# HDC_Det Backend Endpoint Contract

Server: `uv run python server.py` -> `http://127.0.0.1:7799`.

The backend is SAM2-only. Motion ROIs prompt SAM2; HDC and temporal tracking
decide whether a localized silhouette is drone-like.

## `GET /api/state`

Returns device and memory-bank metadata.

```json
{
  "device": "mps",
  "bank": {
    "airframes": [{ "id": "shahed136", "name": "Shahed-136", "views": 3744, "active": true }],
    "total_views": 3744,
    "dim": 10240,
    "gamma": 2.0,
    "canon": 64,
    "strict": 0.70,
    "loose": 0.60
  }
}
```

## `POST /api/video/jobs`

Submit a motion-guided SAM2 clip job.

Request: `multipart/form-data`

- `video`: file, or `frames_dir`: allowlisted server path
- Optional: `fps`, `max_long_side`, `sam_every`, `roi_expand`, `max_frames`, `start`, `end`

```json
{ "job_id": "ab12cd34", "status": "queued" }
```

## `GET /api/video/jobs`

List retained jobs.

```json
{
  "jobs": [
    {
      "job_id": "ab12cd34",
      "status": "running",
      "source": "video",
      "total_frames": 40,
      "processed_frames": 12,
      "mode": "sam2",
      "sam": { "backend": "sam2", "sam_every": 1, "roi_expand": 0.4 }
    }
  ]
}
```

## `GET /api/video/jobs/{job_id}`

Poll status.

```json
{
  "job_id": "ab12cd34",
  "status": "queued|running|done|error",
  "processed_frames": 12,
  "total_frames": 40,
  "width": 1024,
  "height": 576,
  "mode": "sam2",
  "sam": { "backend": "sam2", "sam_every": 1, "roi_expand": 0.4 },
  "error": null
}
```

## `GET /api/video/jobs/{job_id}/run`

Returns the completed run. This is `404` until the job is done.

```json
{
  "header": {
    "source": { "type": "video", "filename": "clip.mp4" },
    "frame_count": 40,
    "width": 1024,
    "height": 576,
    "mode": "sam2",
    "sam": { "backend": "sam2", "sam_every": 1, "roi_expand": 0.4 },
    "device": "mps"
  },
  "frames": [
    {
      "index": 0,
      "motion": [[x, y, w, h]],
      "motion_debug": { "raw_boxes": [], "boxes": [], "rois": [], "tracks": [] },
      "segments": [],
      "tracks": [],
      "confirmed": 0,
      "mode": "sam2"
    }
  ],
  "frame_urls": ["/api/video/jobs/ab12cd34/frames/0"]
}
```

## `GET /api/video/jobs/{job_id}/frames/{n}`

Returns the annotated PNG for frame `n`.

## `DELETE /api/video/jobs/{job_id}`

Deletes a finished job. Returns `409` for queued/running jobs.
