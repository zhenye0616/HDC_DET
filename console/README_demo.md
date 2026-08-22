# HDC Detection Console

The console is a browser client for the live two-stage runtime:

`one seed box -> SAM2 video mask propagation -> HDC silhouette matching`

The seed can be supplied manually. Drone auto mode proposes motion boxes and
selects among them with sustained SAM2/HDC evidence; Tank auto mode uses a
confidence-gated semantic box as a demo-only seeder. Neither seeder makes the
HDC identity decision.

Start the backend from the repository root:

```bash
uv run python -m hdc_det.server
```

Open `http://127.0.0.1:7799/`. The console supports:

- Video-job upload and polling through `/api/video/jobs`
- Incremental raw-frame playback from `/api/video/jobs/{id}/raw-frames/{n}`
- SAM tracking-mask and exact HDC comparison-outline overlays
- Drone and T-72 memory-bank inspection
- A display-only, demo-unqualified projected barrel-tip annotation when the
  T-72 sidecar and pose gates permit it

The projected point is an explainer, not an automatic pixel correspondence
model, and never affects the HDC verdict or temporal confirmation. The next
sprint's automatic point acquisition and lock remain a separate subsystem.

The old single-image `/api/detect`, live `/api/track/*`, SAM1, and YOLO console
paths have been removed.
