"""Report-only evaluation of the temporal subsystem.

Synthetic video has ground truth, so accuracy (ID switches) is measured by
driving the TrackManager from GT-derived detections (tracker isolation, no SAM).
Real video would be compute-only (not implemented here). Writes temporal_eval/.
"""
import argparse
import json
import os

import numpy as np

from temporal import TrackManager, TemporalDetection


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def score_tracking(gt, predicted):
    """ID-switch count via per-frame greedy ONE-TO-ONE IoU matching of GT->pred.
    mostly_tracked uses each GT id's OWN visible-frame count as the denominator
    (so late-appearing tracks aren't undercounted). Per-frame lists of {id,bbox}."""
    last_pred_for_gt, id_switches = {}, 0
    gt_visible, matched = {}, {}
    for gframe, pframe in zip(gt, predicted):
        pairs = sorted(
            ((_iou(g["bbox"], p["bbox"]), gi, pi)
             for gi, g in enumerate(gframe) for pi, p in enumerate(pframe)),
            key=lambda x: -x[0])
        used_g, used_p, frame_match = set(), set(), {}
        for v, gi, pi in pairs:
            if v < 0.3 or gi in used_g or pi in used_p:
                continue
            used_g.add(gi); used_p.add(pi)
            frame_match[gframe[gi]["id"]] = pframe[pi]["id"]
        for g in gframe:
            gid = g["id"]
            gt_visible[gid] = gt_visible.get(gid, 0) + 1
            if gid in frame_match:
                matched[gid] = matched.get(gid, 0) + 1
                pid = frame_match[gid]
                if gid in last_pred_for_gt and last_pred_for_gt[gid] != pid:
                    id_switches += 1
                last_pred_for_gt[gid] = pid
    mostly = sum(1 for gid in gt_visible
                 if matched.get(gid, 0) >= 0.8 * gt_visible[gid])
    total_vis = sum(gt_visible.values())
    recall = (sum(matched.values()) / total_vis) if total_vis else float("nan")
    return {"id_switches": id_switches, "gt_tracks": len(gt_visible),
            "mostly_tracked": mostly, "recall": recall, "frames": len(gt)}


def dets_from_gt(gt_frame, rng):
    """GT boxes -> shuffled, jittered SAM-stage detections (tracker isolation)."""
    order = rng.permutation(len(gt_frame))
    dets = []
    for k in order:
        g = gt_frame[k]
        x, y, w, h = g["bbox"]
        jx, jy = rng.normal(0, 2, size=2)
        dets.append(TemporalDetection(
            bbox=(int(x + jx), int(y + jy), w, h), area=w * h,
            source_stage="sam", score=0.85, verdict="MATCH_STRICT",
            pose=g["pose"]))
    return dets


def run_synthetic(scenario, seed=7, n_frames=12):
    """Drive TrackManager from GT-derived detections (tracker isolation, no SAM)
    and report accuracy + promote latency + novelty hit."""
    from synth_video import generate
    _frames, gt = generate(scenario, seed=seed, n_frames=n_frames)
    rng = np.random.default_rng(seed + 1)
    tm = TrackManager(1280, 720)
    predicted = []
    first_seen, confirmed_at, spawn_frames = {}, {}, []
    prev_ids = set()
    for i, gframe in enumerate(gt):
        tracks = tm.update(dets_from_gt(gframe, rng), i)
        predicted.append([{"id": t.id, "bbox": t.bbox} for t in tracks])
        cur_ids = set()
        for t in tracks:
            cur_ids.add(t.id)
            first_seen.setdefault(t.id, i)
            if t.state == "confirmed" and t.id not in confirmed_at:
                confirmed_at[t.id] = i
        spawn_frames += [i] * len(cur_ids - prev_ids)
        prev_ids = cur_ids
    latencies = [confirmed_at[tid] - first_seen[tid] for tid in confirmed_at]
    # novelty hit: did a track spawn within 1 frame of the appearance frame (6)?
    novelty_hit = (any(abs(f - 6) <= 1 for f in spawn_frames)
                   if scenario == "appearance" else None)
    return {"scenario": scenario, **score_tracking(gt, predicted),
            "promote_latency": float(np.mean(latencies)) if latencies else None,
            "tracks_confirmed": len(confirmed_at),
            "novelty_hit": novelty_hit}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="temporal_eval")
    ap.add_argument("--n-frames", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    results = [run_synthetic(s, args.seed, args.n_frames)
               for s in ("pan", "appearance", "crossing")]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump({"synthetic": results, "data": "synthetic",
                   "note": "accuracy on synthetic GT only; real video would be "
                           "compute-only"}, f, indent=1)
    lines = ["# Temporal eval (synthetic)", ""]
    for r in results:
        lines.append(
            f"- {r['scenario']}: {r['gt_tracks']} GT tracks, "
            f"{r['id_switches']} ID switches, recall {r['recall']:.2f}, "
            f"{r['mostly_tracked']} mostly-tracked, "
            f"promote latency {r['promote_latency']}, "
            f"novelty_hit {r['novelty_hit']} over {r['frames']} frames")
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
