"""Motion-guided SAM2 temporal-path e2e over synthetic, image, or video sources.

Motion ROIs become SAM2 box/point prompts; only those localized silhouettes
reach the HDC bank.
"""
import argparse
import json
import math
import os
import shutil
import subprocess

from hdc import Bank
from annotate import render_frame
from framesource import frames_from_dir, frames_from_video, video_info
from motion import DEFAULT_ROI_EXPAND, SAM2_QUALITY_MOTION_KWARGS, MotionROITracker
from pipeline import process_sequence
from point_match import PointMatcher
from runtime_device import pick_device
from sam2_guided import build_motion_guided_sam2
from trackio import serialize_frame


def _source_count(args):
    return sum(bool(x) for x in (args.scenario, args.frames_dir, args.video))


def _write_mp4(frames_dir, out_path, fps):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("ffmpeg not found; skipping out.mp4")
        return False
    cmd = [
        ffmpeg, "-y", "-framerate", str(fps), "-i",
        os.path.join(frames_dir, "%04d.png"), "-c:v", "libx264",
        "-pix_fmt", "yuv420p", out_path,
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"ffmpeg failed; skipping out.mp4: {e}")
        return False
    print(f"mp4 -> {out_path}")
    return True


def _input_frames(args):
    native_fps = None
    source = None
    if args.scenario:
        from synth_video import generate
        frames, _gt = generate(args.scenario, n_frames=args.n_frames)
        source = {"type": "scenario", "name": args.scenario}
        return enumerate(frames), source, native_fps
    if args.frames_dir:
        source = {"type": "frames_dir", "path": args.frames_dir}
        return frames_from_dir(args.frames_dir, max_long_side=args.max_long_side), source, native_fps
    info = video_info(args.video)
    native_fps = info["fps"]
    source = {"type": "video", "path": args.video, "native_fps": native_fps}
    return frames_from_video(args.video, fps=args.fps, start=args.start,
                             end=args.end, max_frames=args.max_frames,
                             max_long_side=args.max_long_side), source, native_fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--frames-dir", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--n-frames", type=int, default=8)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--max-long-side", type=int, default=1024)
    ap.add_argument("--sam-every", type=int, default=1,
                    help="discovery beats: run motion-guided SAM2 every N frames "
                         "(tracker coasts on motion between beats)")
    ap.add_argument("--roi-expand", type=float, default=DEFAULT_ROI_EXPAND,
                    help="SAM2 motion ROI padding per side, as a fraction of the motion box")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default="track_video_out")
    ap.add_argument("--out", default=None,
                    help="deprecated legacy JSON path; use --out-dir")
    args = ap.parse_args()
    if _source_count(args) != 1:
        ap.error("exactly one of --scenario, --frames-dir, or --video is required")
    if not math.isfinite(args.roi_expand) or not (0.05 <= args.roi_expand <= 1.0):
        ap.error("--roi-expand must be a finite value between 0.05 and 1.0")

    os.makedirs(args.out_dir, exist_ok=True)
    frames_dir = os.path.join(args.out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    device = pick_device(args.device)
    frames, source, native_fps = _input_frames(args)
    gen = build_motion_guided_sam2(device=device)
    motion = MotionROITracker(
        **SAM2_QUALITY_MOTION_KWARGS,
        expand_frac=args.roi_expand,
        # The CLI never publishes motion_debug, so skip the console heatmap.
        publish_motion_field=False,
    )
    bank = Bank.load("bank.npz")
    try:
        point_matcher = PointMatcher.from_render_dir(
            os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "renders"))
    except Exception as exc:
        print(f"point matcher disabled: {exc}")
        point_matcher = None

    rows = []
    dims = {"width": None, "height": None}

    def on_frame(index, frame_rgb, motion_boxes, seg_records, tracks, history):
        if dims["width"] is None:
            dims["height"], dims["width"] = frame_rgb.shape[:2]
        frame_no = len(rows)
        img = render_frame(frame_rgb, motion_boxes, seg_records, tracks, history)
        img.save(os.path.join(frames_dir, f"{frame_no:04d}.png"))
        rows.append(serialize_frame(index, motion_boxes, seg_records, tracks, history))
        confirmed = rows[-1]["confirmed"]
        print(f"frame {index}: {len(motion_boxes)} motion boxes, "
              f"{len(seg_records)} segments, {len(tracks)} tracks, "
              f"{confirmed} confirmed")

    process_sequence(frames, gen, bank, on_frame=on_frame,
                     sam_every=args.sam_every,
                     motion=motion,
                     point_matcher=point_matcher)
    header = {
        "source": source,
        "frame_count": len(rows),
        "width": dims["width"],
        "height": dims["height"],
        "mode": "sam2",
        "sam": {"backend": "sam2",
                "sam_every": args.sam_every,
                "roi_expand": args.roi_expand},
        "device": device,
    }
    run = {"header": header, "frames": rows}
    run_path = os.path.join(args.out_dir, "run.json")
    with open(run_path, "w") as f:
        json.dump(run, f, indent=1)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(run, f, indent=1)

    out_fps = args.fps or native_fps or 6
    _write_mp4(frames_dir, os.path.join(args.out_dir, "out.mp4"), out_fps)
    print(f"run -> {run_path}")


if __name__ == "__main__":
    main()
