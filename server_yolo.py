"""Launch the console backend with the YOLO detector front-end -- SAM-free.

Leaves server.py 100% untouched. We:
  1. set HDC_DET_LIGHT_IMPORT so server.py does NOT load the ViT-B SAM model,
  2. inject the HDC bank ourselves (still needed for the type label),
  3. neuter make_mask_generator (the old SAM path never builds a generator),
  4. swap process_sequence for the detector pipeline.

Result: a clean detector-only server -- YOLO11n -> brightness gate ->
TrackManager, HDC bank = type label. No SAM, no discovery beats, no motion
authority. Faster startup, less memory.

  uv run python server_yolo.py     (serves http://127.0.0.1:7799)
"""
import os
os.environ["HDC_DET_LIGHT_IMPORT"] = "1"   # server.py: skip SAM + bank auto-load

import server                              # app + job worker (no SAM loaded)
from hdc import Bank
from detector import DroneDetector
from detector_pipeline import process_sequence_detector

# bank is still wanted for the type label; load it without SAM
server.BANK = Bank.load("bank.npz")
# the legacy SAM path would build a generator in _run_video_job -- make it a
# harmless no-op since the detector pipeline ignores it.
server.detect.make_mask_generator = lambda *a, **k: None

_DET = DroneDetector(weights="yolo11n.pt", device=server.DEVICE,
                     imgsz=1280, conf=0.20)


def _yolo_process(frames, gen, bank, on_frame=None, generate_lock=None,
                  sam_every=1, **kw):
    # gen / generate_lock / sam_every belong to the old SAM path -- ignored.
    # motion_assist is a per-job UI toggle; read it off the running job.
    job = next((j for j in server.JOBS.values()
                if j.get("status") == "running"), None)
    motion_assist = bool(job["params"].get("motion_assist", False)) if job else False
    return process_sequence_detector(frames, _DET, bank or server.BANK,
                                     on_frame=on_frame, motion_assist=motion_assist)


server.process_sequence = _yolo_process
print("[server_yolo] SAM-FREE detector front-end ACTIVE: YOLO11n -> brightness "
      "gate -> TrackManager; HDC bank = type label.")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(server.app, host="127.0.0.1", port=7799)
