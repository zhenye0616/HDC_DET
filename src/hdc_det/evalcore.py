"""Shared per-frame measurement core for generated masks and validation data.

`score_segments` is pure: it takes already-produced segments plus an injected
score function, so it is unit-testable without loading models.

Geometry constants and bbox_iou live here (the single home) so both this
module and make_demo_scenes share one definition without a circular import.
"""

# Segment filtering + assignment geometry (formerly in make_demo_scenes).
MIN_AREA, MAX_FRAC, IOU_HIT = 40, 0.5, 0.30


def bbox_iou(a, b):
    """IoU of two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def assign_segment(seg_bbox, regions):
    """Assign a segment bbox to the best labeled region.

    A region matches when IoU >= IOU_HIT OR at least 80% of the SEGMENT bbox
    area lies inside the region bbox (containment). Among matches, the
    highest-IoU region wins. Returns (label, region_idx) or ("background", None).
    """
    sx, sy, sw, sh = seg_bbox
    seg_area = sw * sh
    best_label, best_idx, best_iou = "background", None, -1.0
    for i, r in enumerate(regions):
        rb = r["bbox"]
        iou = bbox_iou(seg_bbox, rb)
        ix = max(0, min(sx + sw, rb[0] + rb[2]) - max(sx, rb[0]))
        iy = max(0, min(sy + sh, rb[1] + rb[3]) - max(sy, rb[1]))
        contained = seg_area > 0 and ix * iy >= 0.8 * seg_area
        if (iou >= IOU_HIT or contained) and iou > best_iou:
            best_label, best_idx, best_iou = r["label"], i, iou
    return best_label, best_idx


def score_segments(segments, regions, score_fn, frame_area):
    """Pure core. segments: list of {mask, bbox, area}; score_fn: mask->float|None.
    Returns list of {bbox, score, assigned, region_idx}, dropping segments that
    fail the area gate or whose score_fn returns None."""
    out = []
    for seg in segments:
        if seg["area"] < MIN_AREA or seg["area"] > MAX_FRAC * frame_area:
            continue
        s = score_fn(seg["mask"])
        if s is None:
            continue
        label, idx = assign_segment(seg["bbox"], regions)
        out.append({"bbox": seg["bbox"], "score": s,
                    "assigned": label, "region_idx": idx})
    return out
