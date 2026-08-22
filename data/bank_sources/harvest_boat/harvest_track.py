"""Offline silhouette harvest via SAM2 video propagation (boat PoC).

Seed one box, propagate through the sampled clip, save each frame's mask as
a sil/ PNG (build_bank.py --reals contract: sil/ + accept.txt) plus preview
overlays for curation. Auto-QA drops empty/blown masks and area-jump frames
(identity-switch heuristic); accept.txt lists survivors, one per line.
"""
import argparse
import os

import cv2
import numpy as np

from hdc_det.evalcore import MIN_AREA, MAX_FRAC
from hdc_det.pipeline import build_video_predictor, _stage_frames, _logits_to_mask
from hdc_det.runtime_device import pick_device


def sample_frames(video, fps, max_long_side):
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
    ap.add_argument("--origin", required=True, help="silhouette origin tag")
    ap.add_argument("--seed-box", type=float, nargs=4, required=True)
    ap.add_argument("--seed-frame", type=int, default=0)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max-long-side", type=int, default=1024)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sil_dir = os.path.join(args.out, "sil")
    prev_dir = os.path.join(args.out, "preview")
    os.makedirs(sil_dir, exist_ok=True)
    os.makedirs(prev_dir, exist_ok=True)

    frames = sample_frames(args.video, args.fps, args.max_long_side)
    print(f"{len(frames)} sampled frames")
    h, w = frames[0][1].shape[:2]
    ceiling = MAX_FRAC * h * w

    device = pick_device()
    predictor = build_video_predictor(device)
    jpeg_dir = _stage_frames(frames)
    state = predictor.init_state(video_path=jpeg_dir, offload_video_to_cpu=True)
    predictor.add_new_points_or_box(
        state, frame_idx=args.seed_frame, obj_id=1,
        box=np.asarray(args.seed_box, dtype=np.float32))

    rows = []  # (row, area, name)
    for fidx, obj_ids, logits in predictor.propagate_in_video(state):
        mask = _logits_to_mask(logits)
        area = int(mask.sum())
        name = f"{args.origin}__f{fidx:04d}.png"
        if MIN_AREA <= area <= ceiling:
            cv2.imwrite(os.path.join(sil_dir, name),
                        (mask.astype(np.uint8) * 255))
            over = frames[fidx][1].copy()
            over[mask] = (0.5 * over[mask] + [127, 0, 0]).astype(np.uint8)
            cv2.imwrite(os.path.join(prev_dir, name),
                        cv2.cvtColor(over, cv2.COLOR_RGB2BGR))
            rows.append((fidx, area, name))
        else:
            rows.append((fidx, area, None))
        if fidx % 25 == 0:
            print(f"frame {fidx}: area={area}")

    if hasattr(predictor, "reset_state"):
        predictor.reset_state(state)

    # Auto-QA: median-relative area gate (eval-corpus heuristic: flag >2x
    # jumps; here relative to the running median of kept frames).
    areas = [a for _, a, n in rows if n]
    med = float(np.median(areas)) if areas else 0.0
    accepted, rejected = [], []
    for fidx, area, name in rows:
        if not name:
            continue
        if med and (area > 2.0 * med or area < 0.5 * med):
            rejected.append((name, area))
        else:
            accepted.append(name)
    with open(os.path.join(args.out, "accept.txt"), "w") as f:
        for name in accepted:
            f.write(name + "\n")
        for name, area in rejected:
            f.write(f"# {name}  (area {area} vs median {med:.0f})\n")
    print(f"kept {len(accepted)}, area-flagged {len(rejected)}, "
          f"no-mask {sum(1 for _, _, n in rows if not n)}, median area {med:.0f}")
    print(f"out -> {args.out}")


if __name__ == "__main__":
    main()
