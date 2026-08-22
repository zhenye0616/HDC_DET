"""Offline silhouette harvest via SAM2 video propagation (T-72 pier reals).

Adapted from harvest_boat/harvest_track.py. Differences:
  * --start/--end second bounds so one long source video yields several
    independently seeded segments (the hold-out eval windows are excluded by
    never asking for them).
  * stricter auto-QA: frame-edge truncation, single-blob dominance, and
    adjacent-kept-frame area jump (scale-change tolerant, unlike the boat
    script's running-median gate, because the drone changes altitude a lot).
  * --stride thins near-duplicate consecutive frames after QA.

Writes <out>/sil/*.png (white-on-black), <out>/preview/*.png overlays, and a
per-segment <out>/accept_<origin>.txt (merge_accept.py concatenates them into
the accept.txt that build_bank.py --reals consumes).
"""
import argparse
import os

import cv2
import numpy as np

from hdc_det.evalcore import MIN_AREA, MAX_FRAC
from hdc_det.pipeline import build_video_predictor, _stage_frames, _logits_to_mask
from hdc_det.runtime_device import pick_device


def sample_frames(video, fps, max_long_side, start, end):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(native / fps)) if fps else 1
    first = int(round(start * native))
    last = int(round(end * native)) if end else 10 ** 9
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    out = []
    idx = first
    while idx <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if (idx - first) % step == 0:
            h, w = frame.shape[:2]
            scale = max_long_side / float(max(h, w))
            if scale < 1.0:
                frame = cv2.resize(frame, (round(w * scale), round(h * scale)),
                                   interpolation=cv2.INTER_AREA)
            out.append((idx, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        idx += 1
    cap.release()
    return out


def touches_edge(mask):
    return bool(mask[0].any() or mask[-1].any()
                or mask[:, 0].any() or mask[:, -1].any())


def blob_stats(mask):
    """(largest-component fraction of area, long side of that component)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return 0.0, 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    k = int(np.argmax(areas)) + 1
    frac = float(areas.max()) / float(mask.sum())
    long_side = max(int(stats[k, cv2.CC_STAT_WIDTH]),
                    int(stats[k, cv2.CC_STAT_HEIGHT]))
    return frac, long_side


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--origin", required=True, help="silhouette origin tag")
    ap.add_argument("--seed-box", type=float, nargs=4, required=True)
    ap.add_argument("--seed-frame", type=int, default=0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0)
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--max-long-side", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=2,
                    help="keep every Nth QA-passing frame")
    ap.add_argument("--min-long-side", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sil_dir = os.path.join(args.out, "sil")
    prev_dir = os.path.join(args.out, "preview")
    os.makedirs(sil_dir, exist_ok=True)
    os.makedirs(prev_dir, exist_ok=True)

    frames = sample_frames(args.video, args.fps, args.max_long_side,
                           args.start, args.end)
    print(f"{args.origin}: {len(frames)} sampled frames "
          f"({args.start}-{args.end}s @ {args.fps} fps)")
    h, w = frames[0][1].shape[:2]
    ceiling = MAX_FRAC * h * w

    device = pick_device()
    predictor = build_video_predictor(device)
    jpeg_dir = _stage_frames(frames)
    state = predictor.init_state(video_path=jpeg_dir, offload_video_to_cpu=True)
    predictor.add_new_points_or_box(
        state, frame_idx=args.seed_frame, obj_id=1,
        box=np.asarray(args.seed_box, dtype=np.float32))

    rows = []  # (fidx, mask|None, area, reason)
    for fidx, obj_ids, logits in predictor.propagate_in_video(state):
        mask = _logits_to_mask(logits)
        area = int(mask.sum())
        reason = None
        if area < MIN_AREA:
            reason = "empty"
        elif area > ceiling:
            reason = "blown"
        elif touches_edge(mask):
            reason = "edge"
        else:
            frac, long_side = blob_stats(mask)
            if frac < 0.90:
                reason = f"multiblob{frac:.2f}"
            elif long_side < args.min_long_side:
                reason = f"tiny{long_side}"
        rows.append((fidx, None if reason else mask, area, reason))
        if fidx % 25 == 0:
            print(f"  frame {fidx}: area={area} {reason or 'ok'}")

    if hasattr(predictor, "reset_state"):
        predictor.reset_state(state)

    # Adjacent-kept-frame area jump (identity-switch heuristic), then stride.
    prev_area = None
    survivors = []
    counts = {}
    for fidx, mask, area, reason in rows:
        if reason:
            counts[reason.rstrip("0123456789.")] = \
                counts.get(reason.rstrip("0123456789."), 0) + 1
            continue
        if prev_area and (area > 2.0 * prev_area or area < 0.5 * prev_area):
            counts["areajump"] = counts.get("areajump", 0) + 1
            prev_area = area
            continue
        prev_area = area
        survivors.append((fidx, mask, area))

    accepted = []
    for i, (fidx, mask, area) in enumerate(survivors):
        if i % args.stride:
            counts["thinned"] = counts.get("thinned", 0) + 1
            continue
        name = f"{args.origin}__f{fidx:05d}.png"
        cv2.imwrite(os.path.join(sil_dir, name), mask.astype(np.uint8) * 255)
        over = frames[fidx][1].copy()
        over[mask] = (0.5 * over[mask] + [127, 0, 0]).astype(np.uint8)
        cv2.imwrite(os.path.join(prev_dir, name),
                    cv2.cvtColor(over, cv2.COLOR_RGB2BGR))
        accepted.append(name)

    with open(os.path.join(args.out, f"accept_{args.origin}.txt"), "w") as f:
        for name in accepted:
            f.write(name + "\n")
    print(f"{args.origin}: accepted {len(accepted)} of {len(rows)}  "
          f"rejects={counts}")


if __name__ == "__main__":
    main()
