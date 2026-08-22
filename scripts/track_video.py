"""Leaned drone-tracking CLI: SAM2 video predictor + HDC bank, one seed box.

Sample a clip, seed the SAM2 video predictor with a single box on one frame,
propagate it through the clip on SAM2's own memory, and label every propagated
mask with the HDC bank. The seed box is manual (--seed-box) or, when omitted,
auto-proposed by the camera-motion-compensated seeder (hdc_det/seedbox.py).
Detection stays two-stage: SAM2 segments, the bank identifies.

    uv run python scripts/track_video.py --video footage/clips/real/mi8.mp4 \
        --seed-box 365 250 450 300 --fps 6 --max-long-side 1024 \
        --out-dir track_video_out
    uv run python scripts/track_video.py --video clip.mp4 --out-dir out  # auto

Output: <out-dir>/run.json ({header, decision, frames}), per-frame overlays in
<out-dir>/frames/*.png, and <out-dir>/out.mp4.
"""
import argparse
import json
import os

import cv2

from hdc_det import paths
from hdc_det.hdc import Bank, LOOSE_THRESHOLD
from hdc_det.annotate import render_frame
from hdc_det.partpoints import annotation_path_for_bank, load_annotation
from hdc_det.pipeline import build_video_predictor, segment_and_match
from hdc_det.runtime_device import pick_device
from hdc_det.seedbox import propose_seed_box
from hdc_det.trackio import serialize_frame
from hdc_det.video_goal import (
    enforce_runtime_rule_gate,
    load_runtime_rule,
    runtime_video_decision,
)


def sample_frames(video, fps, max_long_side):
    """Sample a clip to (source_index, rgb_uint8) rows (vp_probe contract)."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(native / fps)) if fps else 1
    out = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            h, w = frame.shape[:2]
            scale = max_long_side / float(max(h, w))
            if scale < 1.0:
                frame = cv2.resize(frame, (round(w * scale), round(h * scale)),
                                   interpolation=cv2.INTER_AREA)
            out.append((idx, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        idx += 1
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--seed-box", type=float, nargs=4, default=None,
                    metavar=("X1", "Y1", "X2", "Y2"),
                    help="target box on the sampled seed frame (processed "
                         "coords); omit to auto-seed via the camera-"
                         "compensated motion proposer (seedbox.py)")
    ap.add_argument("--seed-frame", type=int, default=0,
                    help="row index of the sampled frame the box refers to")
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--max-long-side", type=int, default=1024)
    ap.add_argument("--device", default=None)
    ap.add_argument("--bank", default=None,
                    help="bank selector (overrides HDC_BANK): absolute path, "
                         "repo-relative path, or bare name resolved to "
                         "data/banks/<name>.npz; default data/bank.npz")
    ap.add_argument("--out-dir", default="track_video_out")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    frames_dir = os.path.join(args.out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    device = pick_device(args.device)
    frames = sample_frames(args.video, args.fps, args.max_long_side)
    if not frames:
        raise SystemExit(f"no frames sampled from {args.video}")
    print(f"{len(frames)} sampled frames from {args.video}")

    height, width = frames[0][1].shape[:2]

    seed_box, seed_frame = args.seed_box, args.seed_frame
    if seed_box is None:
        proposals = propose_seed_box(frames)
        if not proposals:
            raise SystemExit("auto-seed found no moving-object candidate; "
                             "supply --seed-box")
        top = proposals[0]
        seed_box, seed_frame = top["box"], top["row"]
        seed = {"mode": "auto", "row": seed_frame, "box": seed_box,
                "confidence": top["confidence"]}
        print(f"auto-seed: row {seed_frame} box {seed_box} "
              f"(confidence {top['confidence']:.2f})")
    else:
        seed = {"mode": "manual", "row": seed_frame, "box": seed_box}

    bank_path = (paths.resolve_bank_path(args.bank) if args.bank
                 else paths.BANK_PATH)
    print(f"bank: {bank_path}")
    bank = Bank.load(bank_path)
    video_rule, video_rule_provenance = load_runtime_rule(
        paths.video_rule_path_for_bank(bank_path),
        fallback_threshold=LOOSE_THRESHOLD,
        bank_path=bank_path,
    )
    required_fps = video_rule_provenance.get("sampling_fps")
    if required_fps is not None and abs(args.fps - float(required_fps)) > 1e-9:
        raise SystemExit(f"locked video rule requires --fps {required_fps}")
    predictor = build_video_predictor(device)

    rows = []

    def on_frame(record, rgb):
        frame_no = len(rows)
        render_frame(rgb, record).save(
            os.path.join(frames_dir, f"{frame_no:04d}.png"))
        rows.append(serialize_frame(record))
        if record.get("verdict") and record.get("bbox") is not None:
            status = f'{record["verdict"]} {record.get("score", 0):.2f}'
        else:
            status = "no match"
        print(f"frame {record['index']}: {status}")

    records = segment_and_match(
        frames,
        seed_box,
        bank,
        predictor,
        seed_frame=seed_frame,
        on_frame=on_frame,
        part_annotation=load_annotation(annotation_path_for_bank(bank_path)),
    )
    decision = runtime_video_decision(
        records,
        video_rule,
        min_video_observations=video_rule_provenance[
            "min_video_observations"
        ],
        min_bbox_longest_side=video_rule_provenance[
            "min_bbox_longest_side"
        ],
        min_largest_component_fraction=video_rule_provenance[
            "min_largest_component_fraction"
        ],
    )
    enforce_runtime_rule_gate(
        decision,
        runtime_ready=video_rule_provenance.get("runtime_ready", False),
    )
    decision["rule_provenance"] = video_rule_provenance

    header = {
        "source": args.video,
        "frame_count": len(rows),
        "width": width,
        "height": height,
        "device": device,
        "seed": seed,
        "sampling_fps": args.fps,
    }
    run_path = os.path.join(args.out_dir, "run.json")
    with open(run_path, "w") as f:
        json.dump(
            {"header": header, "decision": decision, "frames": rows},
            f,
            indent=1,
        )

    mp4_path = os.path.join(args.out_dir, "out.mp4")
    vw = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*"mp4v"),
                         args.fps, (width, height))
    for name in sorted(os.listdir(frames_dir)):
        vw.write(cv2.imread(os.path.join(frames_dir, name)))
    vw.release()
    print(f"mp4 -> {mp4_path}")
    print(f"run -> {run_path}")


if __name__ == "__main__":
    main()
