"""Offline SAM2 video-predictor probe for segmentation experiments.

Seeds one box prompt on the first frame, propagates through the clip with
SAM2's memory attention, and reports per-frame pickup. This intentionally
does not reproduce the full live runtime (quality gates, tiny-mask refinement,
auto-candidate selection, temporal confirmation, or part explanations); use
``scripts/track_video.py`` or ``hdc_det.server`` for runtime behavior.

    uv run python scripts/vp_probe.py --video footage/clips/real/mi8_heldout.mp4 \
        --fps 6 --max-long-side 1024 --seed-box 365 250 450 300 \
        --out-dir footage/runs/seg_only/vp_tiny_mi8

Output: <out-dir>/vp_run.json with per-frame {index, bbox, area}, overlay
frames, and a summary line. Areas far above --max-area are flagged as
"blown" (mask leaked onto terrain/overlay) and excluded from pickup.
"""
import argparse
import json
import os
import shutil
import tempfile
import time

import cv2
import numpy as np


def sample_frames(video, fps, max_long_side):
    """Same sampling contract as track_video.py: (source_index, rgb_frame)."""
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
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--max-long-side", type=int, default=1024)
    ap.add_argument("--seed-box", type=float, nargs=4, required=True,
                    metavar=("X1", "Y1", "X2", "Y2"),
                    help="drone box on the FIRST sampled frame (processed coords)")
    ap.add_argument("--seed-frame", type=int, default=0,
                    help="row index of the sampled frame the box refers to")
    ap.add_argument("--hf-model", default=os.environ.get(
        "HDC_SAM2_HF_MODEL", "facebook/sam2.1-hiera-tiny"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-area", type=float, default=20000.0,
                    help="mask area above this counts as blown, not pickup")
    ap.add_argument("--hdc", action="store_true",
                    help="query bank.npz with each raw mask (no point-match, "
                         "no temporal); colors overlay by verdict")
    ap.add_argument("--bank", default=None,
                    help="bank .npz to query (default: data/bank.npz)")
    ap.add_argument("--save-masks", action="store_true",
                    help="write per-frame binary mask PNGs to <out-dir>/masks "
                         "for silhouette harvesting")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    bank = None
    if args.hdc or args.bank:
        from hdc_det.hdc import Bank
        from hdc_det import paths
        bank = Bank.load(args.bank or paths.BANK_PATH)

    import torch
    device = args.device or ("mps" if torch.backends.mps.is_available()
                             else "cpu")
    frames = sample_frames(args.video, args.fps, args.max_long_side)
    print(f"{len(frames)} sampled frames from {args.video}")

    os.makedirs(args.out_dir, exist_ok=True)
    overlay_dir = os.path.join(args.out_dir, "frames")
    os.makedirs(overlay_dir, exist_ok=True)
    mask_dir = None
    if args.save_masks:
        mask_dir = os.path.join(args.out_dir, "masks")
        os.makedirs(mask_dir, exist_ok=True)

    jpeg_dir = tempfile.mkdtemp(prefix="vp_probe_")
    try:
        for row, (_, rgb) in enumerate(frames):
            cv2.imwrite(os.path.join(jpeg_dir, f"{row:05d}.jpg"),
                        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])

        from sam2.sam2_video_predictor import SAM2VideoPredictor
        predictor = SAM2VideoPredictor.from_pretrained(
            args.hf_model, device=device)
        t0 = time.time()
        state = predictor.init_state(video_path=jpeg_dir,
                                     offload_video_to_cpu=True)
        predictor.add_new_points_or_box(
            state, frame_idx=args.seed_frame, obj_id=1,
            box=np.array(args.seed_box, dtype=np.float32))

        rows = []
        for fidx, obj_ids, logits in predictor.propagate_in_video(state):
            mask = (logits[0] > 0).cpu().numpy().squeeze()
            area = int(mask.sum())
            bbox = None
            if area > 0:
                ys, xs = np.nonzero(mask)
                bbox = [int(xs.min()), int(ys.min()),
                        int(xs.max() - xs.min() + 1),
                        int(ys.max() - ys.min() + 1)]
            if mask_dir is not None and 0 < area <= args.max_area:
                cv2.imwrite(os.path.join(mask_dir, f"{fidx:04d}.png"),
                            mask.astype(np.uint8) * 255)
            hdc_row = None
            if bank is not None and area > 0:
                score, verdict, pose = bank.query(mask)
                hdc_row = {"score": round(float(score), 4),
                           "verdict": verdict,
                           "pose": [round(float(p), 1) for p in pose]}
            rows.append({"row": fidx, "index": frames[fidx][0],
                         "area": area, "bbox": bbox, "hdc": hdc_row})
            rgb = frames[fidx][1].copy()
            if bbox:
                x, y, w, h = bbox
                if area > args.max_area:
                    color = (255, 60, 60)
                elif hdc_row is None:
                    color = (60, 255, 60)
                elif hdc_row["verdict"] == "MATCH_STRICT":
                    color = (60, 255, 60)
                elif hdc_row["verdict"] == "MATCH_LOOSE":
                    color = (255, 220, 40)
                else:
                    color = (255, 60, 60)
                over = rgb.copy()
                over[mask] = (0.4 * over[mask]
                              + 0.6 * np.array(color)).astype(np.uint8)
                rgb = over
                cv2.rectangle(rgb, (x, y), (x + w, y + h), color, 2)
                if hdc_row is not None:
                    label = f'{hdc_row["score"]:.2f} {hdc_row["verdict"]}'
                    cv2.putText(rgb, label, (max(0, x), max(16, y - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            cv2.imwrite(os.path.join(overlay_dir, f"{fidx:04d}.png"),
                        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        elapsed = time.time() - t0
    finally:
        shutil.rmtree(jpeg_dir, ignore_errors=True)

    n = len(rows)
    picked = sum(1 for r in rows if 0 < r["area"] <= args.max_area)
    blown = sum(1 for r in rows if r["area"] > args.max_area)
    empty = n - picked - blown
    gap = cur = 0
    for r in rows:
        if 0 < r["area"] <= args.max_area:
            cur = 0
        else:
            cur += 1
            gap = max(gap, cur)
    summary = {
        "model": args.hf_model, "device": device, "frames": n,
        "pickup_pct": round(100.0 * picked / n, 1),
        "blown_pct": round(100.0 * blown / n, 1),
        "empty_pct": round(100.0 * empty / n, 1),
        "max_gap": gap,
        "fps": round(n / elapsed, 2),
        "elapsed_s": round(elapsed, 1),
    }
    if bank is not None:
        hdc_rows = [r["hdc"] for r in rows if r.get("hdc")]
        verdicts = {}
        for hr in hdc_rows:
            verdicts[hr["verdict"]] = verdicts.get(hr["verdict"], 0) + 1
        scores = sorted(hr["score"] for hr in hdc_rows)
        summary["hdc"] = {
            "verdicts": verdicts,
            "score_mean": round(float(np.mean(scores)), 4) if scores else None,
            "score_p10": round(float(np.percentile(scores, 10)), 4)
            if scores else None,
            "score_p90": round(float(np.percentile(scores, 90)), 4)
            if scores else None,
            "score_max": round(float(max(scores)), 4) if scores else None,
        }
    with open(os.path.join(args.out_dir, "vp_run.json"), "w") as f:
        json.dump({"summary": summary, "seed_box": args.seed_box,
                   "frames": rows}, f)

    mp4_name = ("seeded_seg_plus_hdc.mp4" if bank is not None
                else "seeded_seg_no_preproc.mp4")
    mp4_path = os.path.join(args.out_dir, mp4_name)
    h, w = frames[0][1].shape[:2]
    vw = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*"mp4v"),
                         args.fps, (w, h))
    for name in sorted(os.listdir(overlay_dir)):
        vw.write(cv2.imread(os.path.join(overlay_dir, name)))
    vw.release()
    print(f"seeded segmentation (no preprocessing) overlay video -> {mp4_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
