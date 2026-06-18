# SILHOUETTE-MATCH — web console

A web demo that makes every stage of the shape-based drone detector visible:
**motion → SAM segments → HDC match (strict/loose/reject) → tracking**, plus a
live view of the HDC memory bank.

- `Drone Detection Console.dc.html` — the console (open directly in a browser).
- `server.py` — HTTP backend that wraps the **real** pipeline (`motion`, `detect`/SAM,
  `hdc.Bank`, `temporal.TrackManager`). No results are fabricated.
- `assets/` — real artifacts used by the console offline: the 8 verified demo scenes
  and a curated set of real silhouette renders for the pose-sphere grid.

## Two ways to view

**1. Offline (no backend).** Just open the `.dc.html`. The console runs in
**STANDBY**: it shows the real verified HDC scores on the 8 demo scenes, the real
per-frame tracking log, and the fully real memory-bank explorer. Spatial overlays
(motion boxes / SAM masks / track paths) are the only thing that needs the live service.

**2. Live (real video upload).** Start the backend, then upload a video — the console
extracts frames, streams them to the pipeline, and draws all four stage layers on each frame.

```bash
# from the HDC_Det repo root (where bank.npz + checkpoints/ live)
uv add fastapi uvicorn python-multipart      # one-time; opencv-python optional, for cleaner SAM polygons
# copy the console + assets next to the repo, or serve them from here
uv run python server.py                       # -> http://127.0.0.1:7799
```

Open the console; the status pill flips to **LIVE SERVICE** once it reaches the backend.
Click **UPLOAD VIDEO** and watch detection play out frame by frame. Toggle any stage
layer on/off in the left rail.

## API contract (what the console calls)

| Method | Path | Returns |
|---|---|---|
| `GET`  | `/api/state` | device + bank metadata (airframes, view count, pose grid, thresholds) |
| `POST` | `/api/detect` `image=` | one frame: `segments[]` (bbox, polygon, score, verdict, pose) |
| `POST` | `/api/track/start` | `{session}` |
| `POST` | `/api/track/frame` `frame=,session=,index=` | per-frame `motion[]`, `segments[]`, `tracks[]` |

The console auto-discovers the backend at `http://127.0.0.1:7799`. Change the URL in
the logic class (`state.api`) if you serve it elsewhere.

## Notes
- Bank today is one airframe (Shahed-136, 3,744 silhouette views). The MEMORY BANK tab
  shows empty slots for additional airframes — adding one runs the render sweep and
  encodes its views with the same RFF encoder, no retraining.
- 3D model: Iranian Shahed-136 (Sketchfab, CC-BY) — credit the author in any distribution.
