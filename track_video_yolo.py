"""CLI for the YOLO-detector front-end pipeline (v1, no training).

  uv run python track_video_yolo.py --video clip.mp4 [--fps 6] [--conf 0.2]
                                    [--imgsz 1280] [--bright-max 125]
                                    [--out-dir track_yolo_out]

Writes annotated frames + run.json, same shape as track_video.py, so the
existing console/scrubber can consume it. Detection by YOLO; the HDC bank
attaches a type/pose label per box.
"""
import argparse, json, os
import detect  # MPS float64 patch
from hdc import Bank
from detector import DroneDetector
from detector_pipeline import process_sequence_detector
from annotate import render_frame
from trackio import serialize_frame
from framesource import frames_from_video, frames_from_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None)
    ap.add_argument("--frames-dir", default=None)
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--bright-max", type=float, default=125.0)
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default="track_yolo_out")
    args = ap.parse_args()
    if bool(args.video) == bool(args.frames_dir):
        ap.error("provide exactly one of --video or --frames-dir")

    frames_dir = os.path.join(args.out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    device = detect.pick_device(args.device)
    bank = Bank.load("bank.npz")
    det = DroneDetector(weights=args.weights, device=device,
                        imgsz=args.imgsz, conf=args.conf)
    if args.video:
        frames = frames_from_video(args.video, fps=args.fps)
        source = {"type": "video", "filename": os.path.basename(args.video)}
    else:
        frames = frames_from_dir(args.frames_dir)
        source = {"type": "frames_dir", "path": os.path.realpath(args.frames_dir)}

    rows = []
    dims = {"w": None, "h": None}

    def on_frame(index, frame, motion, segs, tracks, history):
        if dims["w"] is None:
            dims["h"], dims["w"] = frame.shape[:2]
        n = len(rows)
        render_frame(frame, motion, segs, tracks, history).save(
            os.path.join(frames_dir, f"{n:04d}.png"))
        rows.append(serialize_frame(index, motion, segs, tracks, history))
        print(f"frame {index}: {len(segs)} dets, {len(tracks)} tracks, "
              f"{rows[-1]['confirmed']} confirmed")

    process_sequence_detector(frames, det, bank, on_frame=on_frame,
                              bright_max=args.bright_max)
    run = {"header": {"source": source, "frame_count": len(rows),
                      "width": dims["w"], "height": dims["h"],
                      "detector": {"weights": args.weights, "conf": args.conf,
                                   "imgsz": args.imgsz, "bright_max": args.bright_max},
                      "device": device},
           "frames": rows}
    with open(os.path.join(args.out_dir, "run.json"), "w") as f:
        json.dump(run, f, indent=1)
    print(f"wrote {len(rows)} frames -> {args.out_dir}/")


if __name__ == "__main__":
    main()
