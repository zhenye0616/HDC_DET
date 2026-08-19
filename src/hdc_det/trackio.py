"""Shared temporal output helpers.

Pure serializer code lives here so CLI and server video jobs emit identical
rows without importing server globals.
"""
import numpy as np


def _mask_polygon(mask, max_pts=48):
    """Boundary polygon for a boolean mask, with a cv2-free fallback."""
    try:
        import cv2
        m = (mask.astype(np.uint8)) * 255
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return []
        c = max(cnts, key=cv2.contourArea)
        eps = 0.01 * cv2.arcLength(c, True)
        c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(c) > max_pts:
            c = c[:: max(1, len(c) // max_pts)]
        return [[int(x), int(y)] for x, y in c]
    except Exception:
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            return []
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        top, bot = [], []
        step = max(1, (x1 - x0) // max_pts)
        for x in range(x0, x1 + 1, step):
            col = np.nonzero(mask[:, x])[0]
            if len(col):
                top.append([int(x), int(col.min())])
                bot.append([int(x), int(col.max())])
        return top + bot[::-1]


def _track_row(track, history):
    x, y, w, h = [int(v) for v in track.bbox]
    return {
        "id": int(track.id),
        "state": track.state,
        "bbox": [x, y, w, h],
        "evidence": int(track.evidence),
        "hits": int(track.hits),
        "score_best": None if track.score_best is None
        else round(float(track.score_best), 4),
        "verdict_best": track.verdict_best,
        "pose": None if getattr(track, "pose_best", None) is None
        else [round(float(p), 1) for p in track.pose_best],
        "pos_fresh": bool(getattr(track, "pos_fresh", True)),
        "path": history.get(track.id, []),
    }


def serialize_frame(index, motion_boxes, seg_records, tracks, history):
    return {
        "index": int(index),
        "motion": [[int(v) for v in b] for b in motion_boxes],
        "segments": list(seg_records),
        "tracks": [_track_row(t, history) for t in tracks],
        "confirmed": int(sum(1 for t in tracks if t.state == "confirmed")),
    }
