"""Top-K motion-seed selection ablation on three real clips.

The runtime's camera-compensated motion proposer emits up to three boxes, but
the server currently seeds SAM2 with rank 1 without checking the other two.
This ablation runs the real SAM2 video predictor once per proposal, scores the
resulting masks with the live HDC bank (including tiny-target refinement), and
selects a winner using HDC evidence only.  Frozen manual-seed SAM masks are
used strictly after selection to judge whether the selected track is the
actual target.

Primary success metric:
  the HDC-selected candidate overlaps the frozen target mask at IoU >= 0.10
  on at least 80% of comparable frames and has median mask IoU >= 0.30.

Selector (frozen before running):
  1. highest 4-of-7 HDC support floor over the completed track;
  2. highest STRICT-frame rate (score >= 0.70);
  3. highest safe-hit rate (score >= 0.60);
  4. p90 score, median score, valid-mask coverage, motion confidence.

Usage:
  uv run python -u footage/runs/auto_seed_topk_real3/run_ablation.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from hdc_det import paths
from hdc_det.evalcore import MAX_FRAC, MIN_AREA
from hdc_det.framesource import frames_from_video
from hdc_det.hdc import Bank
from hdc_det.pipeline import build_video_predictor
from hdc_det.refine import refine_silhouette, refined_verdict
from hdc_det.seedbox import propose_seed_box


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
WINDOW = 7
MIN_HITS = 4
STRICT = 0.70
SAFE = 0.60
GT_FRAME_IOU = 0.10
GT_PICKUP = 0.80
GT_MEDIAN_IOU = 0.30

CLIPS = (
    "roadside_det",
    "alarabiya_dhiqar",
    "shahed136_nbc",
)


def _clip_meta(clip_id: str) -> dict:
    path = REPO / "footage" / "eval_corpus" / "clips" / f"{clip_id}.json"
    return json.loads(path.read_text())


def _gt_masks(clip_id: str) -> dict[int, np.ndarray]:
    root = REPO / "footage" / "eval_corpus" / "masks" / clip_id
    masks: dict[int, np.ndarray] = {}
    for path in sorted(root.glob("f*.png")):
        source_index = int(path.stem[1:])
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"cannot read frozen target mask: {path}")
        masks[source_index] = mask > 0
    if not masks:
        raise RuntimeError(f"no frozen target masks for {clip_id}")
    return masks


def _stage_frames(frames: list[tuple[int, np.ndarray]]) -> str:
    root = tempfile.mkdtemp(prefix="topk_seed_")
    for row, (_, rgb) in enumerate(frames):
        ok = cv2.imwrite(
            str(Path(root) / f"{row:05d}.jpg"),
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
        if not ok:
            shutil.rmtree(root, ignore_errors=True)
            raise RuntimeError(f"failed to stage row {row}")
    return root


def _tensor_mask(logits) -> np.ndarray:
    value = logits[0]
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value).squeeze() > 0


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError(f"mask shape mismatch: {a.shape} vs {b.shape}")
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


def _support_floor(scores: list[float | None]) -> float:
    """Best threshold supported by at least MIN_HITS in a WINDOW span."""
    if len(scores) < WINDOW:
        windows = [scores]
    else:
        windows = [scores[i : i + WINDOW]
                   for i in range(len(scores) - WINDOW + 1)]
    floors = []
    for window in windows:
        finite = sorted((s for s in window if s is not None), reverse=True)
        if len(finite) >= MIN_HITS:
            floors.append(finite[MIN_HITS - 1])
    return max(floors) if floors else -1.0


def _selector_key(summary: dict) -> tuple[float, ...]:
    return (
        summary["support_floor_4_of_7"],
        summary["strict_rate"],
        summary["safe_hit_rate"],
        summary["score_p90"],
        summary["score_median"],
        summary["valid_coverage"],
        summary["motion_confidence"],
    )


def _draw_contour(image: np.ndarray, mask: np.ndarray,
                  color: tuple[int, int, int], thickness: int) -> None:
    contours, _ = cv2.findContours(mask.astype(np.uint8),
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, color, thickness)


def _run_candidate(*, predictor, bank: Bank, frames, staged: str,
                   gt_masks: dict[int, np.ndarray], proposal: dict,
                   clip_id: str, rank: int, fps: float) -> dict:
    h, w = frames[0][1].shape[:2]
    frame_area = float(h * w)
    ceiling = MAX_FRAC * frame_area
    video_path = HERE / "overlays" / f"{clip_id}_candidate_{rank}.mp4"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(video_path),
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (w, h))
    state = predictor.init_state(video_path=staged, offload_video_to_cpu=True)
    predictor.add_new_points_or_box(
        state,
        frame_idx=int(proposal["row"]),
        obj_id=1,
        box=np.asarray(proposal["box"], dtype=np.float32),
    )
    rows = []
    started = time.time()
    try:
        for fidx, _obj_ids, logits in predictor.propagate_in_video(state):
            raw_mask = _tensor_mask(logits)
            area = int(raw_mask.sum())
            score = None
            verdict = None
            refined = False
            if MIN_AREA <= area <= ceiling:
                bank_mask, refined, _why = refine_silhouette(
                    frames[fidx][1], raw_mask)
                query = bank.query(bank_mask)
                if query is None and refined:
                    query = bank.query(raw_mask)
                    refined = False
                if query is not None:
                    score, verdict, _pose = query
                    score = float(score)
                    if refined:
                        verdict = refined_verdict(score, verdict)

            source_index = int(frames[fidx][0])
            gt_mask = gt_masks.get(source_index)
            gt_iou = _mask_iou(raw_mask, gt_mask) if gt_mask is not None else None
            rows.append({
                "row": int(fidx),
                "source_index": source_index,
                "area": area,
                "score": round(score, 4) if score is not None else None,
                "verdict": verdict,
                "refined": bool(refined),
                "gt_mask_iou": round(gt_iou, 4) if gt_iou is not None else None,
            })

            image = cv2.cvtColor(frames[fidx][1], cv2.COLOR_RGB2BGR)
            if raw_mask.any():
                _draw_contour(image, raw_mask, (0, 165, 255), 2)
            if gt_mask is not None and gt_mask.any():
                _draw_contour(image, gt_mask, (80, 220, 80), 1)
            if int(fidx) == int(proposal["row"]):
                x1, y1, x2, y2 = [int(v) for v in proposal["box"]]
                cv2.rectangle(image, (x1, y1), (x2, y2), (255, 220, 0), 2)
            label = f"candidate {rank}  score={score:.3f}" if score is not None \
                else f"candidate {rank}  no score"
            if gt_iou is not None:
                label += f"  GT IoU={gt_iou:.3f}"
            cv2.putText(image, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(image)
    finally:
        writer.release()
        if hasattr(predictor, "reset_state"):
            predictor.reset_state(state)

    score_sequence = [r["score"] for r in rows]
    finite_scores = np.asarray([s for s in score_sequence if s is not None],
                               dtype=np.float64)
    n_rows = len(rows)
    gt_ious = [r["gt_mask_iou"] for r in rows
               if r["gt_mask_iou"] is not None]
    gt_pickup = (sum(v >= GT_FRAME_IOU for v in gt_ious) / len(gt_ious)
                 if gt_ious else 0.0)
    gt_median = float(np.median(gt_ious)) if gt_ious else 0.0
    correct = (bool(gt_ious) and gt_pickup >= GT_PICKUP
               and gt_median >= GT_MEDIAN_IOU)
    summary = {
        "rank": rank,
        "proposal": proposal,
        "motion_confidence": float(proposal["confidence"]),
        "emitted_frames": n_rows,
        "valid_scores": int(finite_scores.size),
        "valid_coverage": round(float(finite_scores.size / max(1, n_rows)), 4),
        "support_floor_4_of_7": round(_support_floor(score_sequence), 4),
        "strict_hits": int(np.sum(finite_scores >= STRICT)),
        "strict_rate": round(float(np.mean(finite_scores >= STRICT)), 4)
        if finite_scores.size else 0.0,
        "safe_hits": int(np.sum(finite_scores >= SAFE)),
        "safe_hit_rate": round(float(np.mean(finite_scores >= SAFE)), 4)
        if finite_scores.size else 0.0,
        "score_p90": round(float(np.percentile(finite_scores, 90)), 4)
        if finite_scores.size else -1.0,
        "score_median": round(float(np.median(finite_scores)), 4)
        if finite_scores.size else -1.0,
        "gt_frames_compared": len(gt_ious),
        "gt_pickup_at_iou_0_10": round(gt_pickup, 4),
        "gt_median_mask_iou": round(gt_median, 4),
        "gt_mean_mask_iou": round(float(np.mean(gt_ious)), 4)
        if gt_ious else 0.0,
        "correct_target": correct,
        "elapsed_s": round(time.time() - started, 1),
        "overlay_video": str(video_path.relative_to(HERE)),
    }
    summary["selector_key"] = [round(v, 4) for v in _selector_key(summary)]
    return {"summary": summary, "rows": rows}


def _run_clip(*, predictor, bank: Bank, clip_id: str) -> dict:
    meta = _clip_meta(clip_id)
    frames = list(frames_from_video(meta["video"], fps=meta["fps"],
                                    max_long_side=meta["max_long_side"]))
    proposals = propose_seed_box(frames)
    if not proposals:
        return {"clip_id": clip_id, "meta": meta, "proposals": [],
                "candidates": [], "selected_rank": None,
                "selected_correct": False, "error": "no motion proposals"}
    gt_masks = _gt_masks(clip_id)
    staged = _stage_frames(frames)
    candidates = []
    try:
        for rank, proposal in enumerate(proposals, 1):
            print(f"  candidate {rank}/{len(proposals)} row={proposal['row']} "
                  f"box={proposal['box']} motion={proposal['confidence']}",
                  flush=True)
            result = _run_candidate(
                predictor=predictor,
                bank=bank,
                frames=frames,
                staged=staged,
                gt_masks=gt_masks,
                proposal=proposal,
                clip_id=clip_id,
                rank=rank,
                fps=float(meta["fps"]),
            )
            candidates.append(result)
            s = result["summary"]
            print(f"    support={s['support_floor_4_of_7']:.3f} "
                  f"strict={s['strict_hits']} safe={s['safe_hits']} "
                  f"GT-pickup={s['gt_pickup_at_iou_0_10']:.1%} "
                  f"GT-med-IoU={s['gt_median_mask_iou']:.3f} "
                  f"correct={s['correct_target']}", flush=True)
    finally:
        shutil.rmtree(staged, ignore_errors=True)

    selected = max(candidates, key=lambda c: _selector_key(c["summary"]))
    oracle = max(candidates,
                 key=lambda c: (c["summary"]["gt_pickup_at_iou_0_10"],
                                c["summary"]["gt_median_mask_iou"]))
    return {
        "clip_id": clip_id,
        "meta": {
            "video": meta["video"],
            "domain": meta["domain"],
            "suspect": meta["suspect"],
            "manual_seed_frame": meta["seed_frame"],
            "manual_seed_box": meta["seed_box"],
            "frames_total": len(frames),
        },
        "proposals": proposals,
        "candidates": candidates,
        "rank1_correct": candidates[0]["summary"]["correct_target"],
        "selected_rank": selected["summary"]["rank"],
        "selected_correct": selected["summary"]["correct_target"],
        "oracle_rank": oracle["summary"]["rank"],
        "oracle_available": oracle["summary"]["correct_target"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    output = HERE / "results.json"
    bank = Bank.load(paths.BANK_PATH)
    predictor = build_video_predictor(device=args.device)
    results = {
        "schema_version": 1,
        "clips": [],
        "selector": {
            "window": WINDOW,
            "min_hits": MIN_HITS,
            "strict": STRICT,
            "safe": SAFE,
            "order": [
                "support_floor_4_of_7",
                "strict_rate",
                "safe_hit_rate",
                "score_p90",
                "score_median",
                "valid_coverage",
                "motion_confidence",
            ],
        },
        "success_metric": {
            "frame_iou": GT_FRAME_IOU,
            "pickup": GT_PICKUP,
            "median_iou": GT_MEDIAN_IOU,
        },
    }
    for clip_id in CLIPS:
        print(f"\n=== {clip_id} ===", flush=True)
        clip_result = _run_clip(predictor=predictor, bank=bank,
                                clip_id=clip_id)
        results["clips"].append(clip_result)
        output.write_text(json.dumps(results, indent=2) + "\n")
        print(f"  SELECT rank={clip_result['selected_rank']} "
              f"correct={clip_result['selected_correct']} "
              f"oracle={clip_result['oracle_rank']}", flush=True)

    passed = sum(c["selected_correct"] for c in results["clips"])
    baseline = sum(c["rank1_correct"] for c in results["clips"])
    results["summary"] = {
        "clips": len(results["clips"]),
        "rank1_passed": baseline,
        "topk_selected_passed": passed,
        "all_passed": passed == len(results["clips"]),
    }
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nRESULT: rank1 {baseline}/{len(results['clips'])}; "
          f"top-K selector {passed}/{len(results['clips'])}", flush=True)
    print(f"full results: {output}", flush=True)


if __name__ == "__main__":
    main()
