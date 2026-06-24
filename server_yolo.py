"""Launch the console backend with the YOLO detector front-end.

Leaves server.py 100% untouched: imports it (starts the app + job worker),
then swaps the per-job processing function for the detector pipeline at runtime.
The job worker resolves `process_sequence` as a module global at call time, so
the swap takes effect for every video job.

  uv run python server_yolo.py     (serves http://127.0.0.1:7799)
"""
import server                       # loads BANK (+SAM, unused) and starts worker
from detector import DroneDetector
from detector_pipeline import process_sequence_detector

_DET = DroneDetector(weights="yolo11n.pt", device=server.DEVICE,
                     imgsz=1280, conf=0.20)


def _yolo_process(frames, gen, bank, on_frame=None, generate_lock=None,
                  sam_every=1, **kw):
    # gen / generate_lock / sam_every belong to the old SAM path -- ignored.
    return process_sequence_detector(frames, _DET, bank, on_frame=on_frame)


server.process_sequence = _yolo_process
print("[server_yolo] detector front-end ACTIVE: YOLO11n -> brightness gate -> "
      "TrackManager; HDC bank = type label. SAM-everything path bypassed.")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(server.app, host="127.0.0.1", port=7799)
