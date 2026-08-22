# Detection Runtime API — V1 Public Contract

Server: `uv run python -m hdc_det.server` -> `http://127.0.0.1:7799`.

The API accepts a clip for one of two target presets, publishes frame results
while the job runs, and returns the completed target decision.

## Public responses and internal provenance

All endpoints below return a public projection. Public responses omit model or
checkpoint IDs, automatic-seeding strategy internals, server filesystem paths,
and raw worker exception text. A failed worker returns a stable customer-safe
message instead of its internal exception.

The job's internal `run.json` is not served verbatim. It retains the full
runtime, seed, reference-library, rule, timing, and artifact provenance needed
for local diagnostics and reproducibility.

## `GET /api/state`

Returns the available target presets, the two queue limits used by the UI, and
public active-reference metadata. Hardware, model, buffering implementation,
and resource-ceiling details remain internal.

```json
{
  "target_presets": [
    { "id": "drone", "bank_id": "shahed136" },
    { "id": "tank", "bank_id": "t72_v1" }
  ],
  "limits": {
    "max_queued_jobs": 4,
    "max_retained_jobs": 10
  },
  "bank": {
    "id": "shahed136",
    "name": "Shahed-136",
    "strict": 0.70,
    "loose": 0.50,
    "video_rule": {
      "threshold": 0.58,
      "window_observations": 7,
      "min_hits": 4
    }
  }
}
```

## `GET /api/reference-libraries`

Returns lean, read-only previews for the fixed Drone and Tank reference
libraries. `limit` controls the number of sample thumbnails per library and is
clamped to `1..12` (default `8`). This endpoint cannot discover or activate
developer banks and does not expose paths, source families, poses, or other
reference provenance.

```json
{
  "libraries": [
    {
      "preset": "drone",
      "id": "shahed136",
      "name": "Shahed-136",
      "memory_count": 1968,
      "samples": [
        {
          "index": 0,
          "thumb": "/api/bank/memories/0.png?bank=shahed136"
        }
      ]
    },
    {
      "preset": "tank",
      "id": "t72_v1",
      "name": "T72 V1",
      "memory_count": 2027,
      "samples": []
    }
  ]
}
```

## `POST /api/video/jobs`

Submits a Drone or Tank job. Request body: `multipart/form-data`.

- `video`: uploaded file, or `frames_dir`: an allowlisted developer path;
  provide exactly one.
- `target_preset`: `drone` or `tank` (default: `drone`).
- `seed_box`: `auto` or manual `x1,y1,x2,y2` coordinates.
- `seed_frame`: sampled-frame row for a manual box (default: `0`).
- Optional: `fps`, `max_long_side`, `max_frames`, `start`, `end`.

If `fps` is supplied, it must match the selected preset's locked rule.

Queued response (`201`):

```json
{
  "job_id": "ab12cd34",
  "status": "queued",
  "target_preset": "tank",
  "bank": {
    "id": "t72_v1",
    "name": "T72 V1"
  },
  "playback_buffer_frames": 3
}
```

## `GET /api/video/jobs`

Lists retained jobs using the same public status shape as the single-job
endpoint.

```json
{
  "jobs": [
    {
      "job_id": "ab12cd34",
      "status": "running",
      "phase": "propagating_auto",
      "target_preset": "tank",
      "source": "video",
      "total_frames": 70,
      "processed_frames": 18,
      "publish_fps": 5.9,
      "playback_buffer_frames": 3,
      "width": 1024,
      "height": 576,
      "bank": { "id": "t72_v1", "name": "T72 V1" },
      "seed": {
        "mode": "auto",
        "target_preset": "tank",
        "row": 0,
        "box": [112.0, 84.0, 486.0, 392.0]
      }
    }
  ]
}
```

## `GET /api/video/jobs/{job_id}`

Returns one job status. `status` is `queued`, `running`, `done`, or `error`.
The response may also contain aggregate `timings` (`pipeline_fps` and
`total_seconds`). On failure, `error` contains only the stable public message.

```json
{
  "job_id": "ab12cd34",
  "status": "running",
  "phase": "propagating_auto",
  "target_preset": "tank",
  "source": "video",
  "processed_frames": 18,
  "total_frames": 70,
  "publish_fps": 5.9,
  "playback_buffer_frames": 3,
  "width": 1024,
  "height": 576
}
```

## `GET /api/video/jobs/{job_id}/progress?after=N`

Returns only frame rows published at or after the requested offset. Clients
advance with `next_offset`; a running response keeps the canonical `decision`
null and may include a `provisional_decision`. Frame URLs are valid when their
rows are published.

```json
{
  "job_id": "ab12cd34",
  "target_preset": "tank",
  "status": "running",
  "phase": "propagating_auto",
  "complete": false,
  "total_frames": 70,
  "processed_frames": 18,
  "publish_fps": 5.9,
  "offset": 17,
  "next_offset": 18,
  "header": {
    "source": { "type": "video", "filename": "clip.mp4" },
    "target_preset": "tank",
    "frame_count": 18,
    "total_frame_count": 70,
    "width": 1024,
    "height": 576,
    "playback_buffer_frames": 3,
    "sampling_fps": 6.0,
    "bank": { "id": "t72_v1", "name": "T72 V1" },
    "seed": {
      "mode": "auto",
      "target_preset": "tank",
      "row": 0,
      "box": [112.0, 84.0, 486.0, 392.0]
    }
  },
  "provisional_decision": {
    "final": false,
    "revision": 18,
    "as_of_observation": 17,
    "window_complete": true,
    "confirmed": true,
    "confirmed_as_of_observation": 12,
    "eligible": true,
    "verdict": "MATCH_FAMILY",
    "observation_count": 18,
    "hit_count": 12,
    "hit_observation_indices": [0, 1, 3, 4, 6, 7, 8, 10, 11, 12, 14, 17],
    "usable_observation_indices": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
    "confidence": 0.73,
    "first_confirmation_window": {
      "start_observation": 6,
      "end_observation": 12,
      "hits": 5
    },
    "rule": {
      "threshold": 0.68,
      "window_observations": 7,
      "min_hits": 4
    }
  },
  "decision": null,
  "frames": [
    {
      "index": 17,
      "segments": [
        {
          "bbox": [118, 87, 366, 301],
          "score": 0.79,
          "verdict": "MATCH_STRICT",
          "pose": [135.0, -30.0, 0.0],
          "memory_index": 812,
          "polygon": [[118, 87], [484, 88], [470, 388]],
          "comparison_polygon": [[120, 89], [482, 90], [468, 386]],
          "part_points": {
            "status": "placed",
            "point_set": "barrel_tip",
            "experimental": false,
            "qualified": false,
            "accuracy_qualified": false,
            "decision_role": "display_only",
            "display_pose": [135.0, -30.0, 0.0],
            "pose_source": "identity_first_hand",
            "pose_confidence": "known",
            "gate": 0.42,
            "threshold": 0.60,
            "blocked": false,
            "points": [{
              "name": "barrel_tip",
              "part": "BARREL",
              "x": 476.2,
              "y": 104.8,
              "label": "BARREL TIP",
              "identified": true
            }]
          }
        }
      ]
    }
  ],
  "frame_urls": ["/api/video/jobs/ab12cd34/frames/17"],
  "raw_frame_urls": ["/api/video/jobs/ab12cd34/raw-frames/17"]
}
```

`provisional_decision.revision` always equals that response's `next_offset`,
so its evidence indices never refer to an unpublished frame.
`as_of_observation` is the newest zero-based observation evaluated by that
snapshot. Positive provisional confirmation is suppressed until one complete
rule window has been published. `first_confirmation_window` preserves the
temporal evidence onset, while `confirmed_as_of_observation` reports the later
observation where the complete-window, quality, eligibility, and runtime gates
first all became true.

A provisional decision is always marked `final: false`. If processing fails,
the last snapshot may remain available for diagnostics but is never promoted:
canonical `decision` stays null. When processing succeeds, the completed
canonical decision replaces the provisional snapshot and `/run` remains the
source of truth.

Each frame row always has `index` and `segments`. `segments` is empty when no
usable target outline exists. A matched segment contains its frame-space box
and display polygon, score, verdict, pose, and—when available—the exact winning
reference `memory_index`. An optional `comparison_polygon` is the frame-space
outline used by the display-only HDC shape comparison. Tank rows may also carry
`part_points`. That nested object is a projected, demo-unqualified annotation,
not automatic pixel point matching, and is never decision-bearing.

`status: "placed"` emits exactly one `barrel_tip`; a raw HDC `REJECT` may
instead emit the explicitly non-affirmative `barrel_like_tip` with
`identified: false` and `evidence: "low"`. Other statuses carry an empty
`points` array and explain why placement was withheld, including
`orientation_ambiguous`, `no_first_hand_pose`, `missing_pose_key`,
`missing_barrel_tip`, `annotation_missing`,
`refined_coordinates_unsupported`, `invalid_gate`, or `internal_error`.
Unknown statuses must be treated as withheld. Internal bank-row/search
diagnostics and refinement provenance remain only in `run.json`.

## `GET /api/video/jobs/{job_id}/run`

Returns `404` until the job is done. The public response contains the completed
header and decision, the same lean frame rows used by the progress endpoint,
and URLs for all published frames.

```json
{
  "header": {
    "source": { "type": "video", "filename": "clip.mp4" },
    "target_preset": "tank",
    "frame_count": 70,
    "width": 1024,
    "height": 576,
    "playback_buffer_frames": 3,
    "sampling_fps": 6.0,
    "bank": { "id": "t72_v1", "name": "T72 V1" }
  },
  "decision": {
    "confirmed": true,
    "confirmed_as_of_observation": 12,
    "eligible": true,
    "verdict": "MATCH_FAMILY",
    "target_preset": "tank",
    "observation_count": 70,
    "hit_count": 52,
    "confidence": 0.81,
    "first_confirmation_window": {
      "start_observation": 6,
      "end_observation": 12,
      "hits": 5
    }
  },
  "frames": [
    {
      "index": 0,
      "segments": []
    }
  ],
  "frame_urls": ["/api/video/jobs/ab12cd34/frames/0"],
  "raw_frame_urls": ["/api/video/jobs/ab12cd34/raw-frames/0"]
}
```

`confirmed_as_of_observation` is live-availability metadata. The timeline onset
continues to come from `first_confirmation_window.end_observation`.

## Frame image endpoints

- `GET /api/video/jobs/{job_id}/frames/{n}` returns frame `n` as PNG.
- `GET /api/video/jobs/{job_id}/raw-frames/{n}` returns the unannotated source
  frame as PNG.

## `DELETE /api/video/jobs/{job_id}`

Deletes a finished job. Returns `409` for queued or running jobs.
