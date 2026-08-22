"""Stage 1 of the bank-eval harness: freeze seeded SAM2 masks as an eval corpus.

Runs the leaned runtime's SAM2 video predictor over ONE clip from a single
seed box, propagates the mask through the sampled clip, and writes every
non-empty propagated mask to disk as a raw 1-bit PNG plus a labeled manifest
row. It performs NO HDC/bank scoring — the corpus stays raw so the eval stage
(stage 2) can apply area gates and bank thresholds however it likes.

Like scripts/vp_probe.py, propagation is FORWARD-ONLY from the seed frame
(SAM2VideoPredictor.propagate_in_video default): sampled rows BEFORE
--seed-frame get no mask and are counted as empty frames. Put the seed on or
before the first frame you care about.

Run:
    uv run python tools/build_eval_corpus.py \
        --video footage/clips/real/shahed_136.mp4 --clip-id shahed_136 \
        --label pos --domain real --suspect --group vid136 \
        --seed-frame 6 --seed-box 275 390 350 445 \
        --fps 6 --max-long-side 1024

Output layout under --corpus (default footage/eval_corpus):
    masks/<clip_id>/f{source_frame:06d}.png   one 1-bit full-frame mask/row
    manifest.csv                              one row per saved mask
    clips/<clip_id>.json                      per-clip run metadata

Re-running a clip_id fully replaces it: masks/<clip_id>/ is deleted and
manifest.csv is rewritten with that clip's old rows dropped and every other
clip's rows preserved (stable sort by clip_id then frame). No duplicate rows.
"""
import argparse
import csv
import json
import os
import shutil
import tempfile
import time

import numpy as np
from PIL import Image

from hdc_det.framesource import frames_from_video
from hdc_det.pipeline import DEFAULT_HF_MODEL, build_video_predictor
from hdc_det.runtime_device import pick_device

MANIFEST_COLUMNS = [
    "mask_path", "clip_id", "label", "domain", "group", "suspect",
    "row", "frame", "area", "bbox_x", "bbox_y", "bbox_w", "bbox_h",
]


def _mask_bbox(mask):
    """x, y, w, h of the mask's nonzero extent (assumes mask.any())."""
    ys, xs = np.nonzero(mask)
    return (int(xs.min()), int(ys.min()),
            int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))


def _rewrite_manifest(manifest_path, clip_id, new_rows):
    """Drop clip_id's old rows, add new_rows, stable-sort by (clip_id, frame)."""
    kept = []
    if os.path.exists(manifest_path):
        with open(manifest_path, newline="") as f:
            for r in csv.DictReader(f):
                if r["clip_id"] != clip_id:
                    kept.append(r)
    kept.extend(new_rows)
    kept.sort(key=lambda r: (r["clip_id"], int(r["frame"])))
    with open(manifest_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows(kept)


def build_corpus(args):
    device = pick_device(args.device)
    frames = list(frames_from_video(args.video, fps=args.fps,
                                    max_frames=args.max_frames,
                                    max_long_side=args.max_long_side))
    if not frames:
        raise SystemExit(f"no frames sampled from {args.video}")
    if not 0 <= args.seed_frame < len(frames):
        raise SystemExit(
            f"--seed-frame {args.seed_frame} out of range: only "
            f"{len(frames)} sampled rows (0..{len(frames) - 1}); with "
            f"--max-frames, keep at least seed_frame+1 rows")
    print(f"{len(frames)} sampled frames from {args.video} on {device}")

    corpus = os.path.abspath(args.corpus)
    mask_dir = os.path.join(corpus, "masks", args.clip_id)
    if os.path.isdir(mask_dir):
        shutil.rmtree(mask_dir)
    os.makedirs(mask_dir, exist_ok=True)
    os.makedirs(os.path.join(corpus, "clips"), exist_ok=True)

    suspect = 1 if args.suspect else 0
    predictor = build_video_predictor(device, hf_model=args.hf_model)

    jpeg_dir = tempfile.mkdtemp(prefix="eval_corpus_")
    rows = []
    areas = []
    empty_frames = 0
    t0 = time.time()
    try:
        for row, (_, rgb) in enumerate(frames):
            Image.fromarray(rgb).save(
                os.path.join(jpeg_dir, f"{row:05d}.jpg"), quality=95)

        state = predictor.init_state(video_path=jpeg_dir,
                                     offload_video_to_cpu=True)
        predictor.add_new_points_or_box(
            state, frame_idx=args.seed_frame, obj_id=1,
            box=np.asarray(args.seed_box, dtype=np.float32))

        for fidx, _obj_ids, logits in predictor.propagate_in_video(state):
            obj = logits[0]
            arr = obj.cpu().numpy() if hasattr(obj, "cpu") else np.asarray(obj)
            mask = np.squeeze(arr) > 0
            area = int(mask.sum())
            if area == 0:
                empty_frames += 1
                continue
            source_frame = int(frames[fidx][0])
            rel_path = os.path.join("masks", args.clip_id,
                                    f"f{source_frame:06d}.png")
            Image.fromarray(mask).convert("1").save(
                os.path.join(corpus, rel_path))
            x, y, w, h = _mask_bbox(mask)
            areas.append(area)
            rows.append({
                "mask_path": rel_path, "clip_id": args.clip_id,
                "label": args.label, "domain": args.domain,
                "group": args.group, "suspect": suspect,
                "row": fidx, "frame": source_frame, "area": area,
                "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h,
            })
    finally:
        shutil.rmtree(jpeg_dir, ignore_errors=True)
    elapsed = time.time() - t0

    _rewrite_manifest(os.path.join(corpus, "manifest.csv"), args.clip_id, rows)

    meta = {
        "video": os.path.abspath(args.video), "clip_id": args.clip_id,
        "label": args.label, "domain": args.domain, "group": args.group,
        "suspect": bool(suspect), "seed_frame": args.seed_frame,
        "seed_box": [float(v) for v in args.seed_box], "fps": args.fps,
        "max_long_side": args.max_long_side, "model": args.hf_model,
        "device": device, "frames_total": len(frames),
        "masks_saved": len(rows), "empty_frames": empty_frames,
        "area_min": int(min(areas)) if areas else None,
        "area_median": int(np.median(areas)) if areas else None,
        "area_max": int(max(areas)) if areas else None,
        "elapsed_s": round(elapsed, 1),
    }
    with open(os.path.join(corpus, "clips", f"{args.clip_id}.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"{args.clip_id}: {len(rows)} masks saved, {empty_frames} empty "
          f"frames, {elapsed:.1f}s -> {corpus}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--clip-id", required=True)
    ap.add_argument("--label", required=True, choices=("pos", "confuser"))
    ap.add_argument("--domain", required=True, choices=("real", "synthetic"))
    ap.add_argument("--suspect", action="store_true",
                    help="mark this clip's GT identity as uncertain")
    ap.add_argument("--group", required=True,
                    help="leakage-group id (clips sharing a source/scene)")
    ap.add_argument("--seed-frame", type=int, default=0,
                    help="sampled-row index the seed box refers to")
    ap.add_argument("--seed-box", type=float, nargs=4, required=True,
                    metavar=("X1", "Y1", "X2", "Y2"),
                    help="target box on --seed-frame (processed coords)")
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--max-long-side", type=int, default=1024)
    ap.add_argument("--corpus", default="footage/eval_corpus")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="cap sampled rows (smoke tests); keep >= seed_frame+1")
    ap.add_argument("--hf-model", default=DEFAULT_HF_MODEL)
    ap.add_argument("--device", default=None)
    build_corpus(ap.parse_args())


if __name__ == "__main__":
    main()
