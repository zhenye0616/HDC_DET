# SILHOUETTE-MATCH Web Console

The current console uses one runtime path:

`motion ROI tracker -> SAM2 prompts -> HDC match -> temporal tracking`

Start the backend from the repository root:

```bash
uv run python server.py
```

Open `http://127.0.0.1:7799/`. The console supports:

- Video-job upload and polling through `/api/video/jobs`
- Motion heat-map overlay from `motion_debug`
- Annotated frame playback from `/api/video/jobs/{id}/frames/{n}`
- Memory-bank inspection for the Shahed-136 silhouette bank

The old single-image `/api/detect`, live `/api/track/*`, SAM1, and YOLO console
paths have been removed.
