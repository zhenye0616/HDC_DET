"""Full temporal-path e2e on a frame sequence: spatial SAM discovery + motion
ROI proposal -> RFF bank query -> VSA TrackManager. Demo/integration entry point;
the single-image detect.py path is unchanged.

Scope: SAM runs FULL-FRAME every frame (discovery anchor) and motion boxes are
fed to the tracker as motion-stage proposals. Using tm.rois() to crop SAM to
proposed ROIs (skipping full-frame work between discovery beats) is the spec's
guarded optimization and is intentionally NOT done here - this entry point
favors correctness over the SAM-cost saving. The `motion_rois` count is logged
for visibility into what the optimization would target.

Usage:
  uv run python track_video.py --scenario crossing --n-frames 8 [--device mps|cpu]
"""
import argparse
import json

import numpy as np
import torch

from hdc import Bank
from evalcore import MIN_AREA, MAX_FRAC
from motion import MotionProposer
from temporal import TrackManager, TemporalDetection
import detect  # noqa: F401  (MPS float64 monkeypatch + build_sam)


def _sam_detections(gen, bank, frame):
    masks = gen.generate(frame)
    fa = frame.shape[0] * frame.shape[1]
    dets = []
    for m in masks:
        area = int(m["area"])
        if area < MIN_AREA or area > MAX_FRAC * fa:
            continue
        q = bank.query(m["segmentation"])
        if q is None:
            continue
        score, verdict, pose = q
        x, y, w, h = (int(v) for v in m["bbox"])
        dets.append(TemporalDetection((x, y, w, h), area, "sam",
                                      score=score, verdict=verdict, pose=tuple(pose)))
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="crossing")
    ap.add_argument("--n-frames", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="track_video_out.json")
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")

    from synth_video import generate
    frames, gt = generate(args.scenario, n_frames=args.n_frames)
    gen = detect.build_sam(device, pred_iou=0.88, stability=0.92)
    bank = Bank.load("bank.npz")
    mp = MotionProposer()
    tm = TrackManager(1280, 720)

    log = []
    for i, frame in enumerate(frames):
        motion_boxes = mp.update(frame)
        tm.update([TemporalDetection(b, b[2] * b[3], "motion") for b in motion_boxes], i)
        rois_before = len(tm.rois())
        tracks = tm.update(_sam_detections(gen, bank, frame), i)
        confirmed = [t for t in tracks if t.state == "confirmed"]
        log.append({"frame": i, "motion_rois": rois_before,
                    "tracks": len(tracks), "confirmed": len(confirmed),
                    "track_ids": [t.id for t in tracks]})
        print(f"frame {i}: {len(motion_boxes)} motion boxes, {len(tracks)} tracks, "
              f"{len(confirmed)} confirmed")

    with open(args.out, "w") as f:
        json.dump({"scenario": args.scenario, "frames": log}, f, indent=1)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
