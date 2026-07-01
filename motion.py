"""Cheap pre-SAM region proposers.

`MotionProposer` is the original minimal frame-difference box extractor used by
the existing temporal path.

`MotionROITracker` is the v2 motion front end for promptable segmenters: it can
stabilize camera shake, extract cleaned residual-motion components, associate
them over time, and return expanded prompt ROIs.
"""
import base64
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from evalcore import MIN_AREA, MAX_FRAC

DEFAULT_ROI_EXPAND = 0.40

# Width (in cells) of the downsampled continuous motion field published for the
# console heatmap. Height is derived from the frame aspect ratio.
MOTION_FIELD_GRID_W = 64

SAM2_QUALITY_MOTION_KWARGS = {
    "max_rois": 3,
    "prompt_min_hits": 3,
}


def _gray(frame):
    return frame[..., :3].mean(axis=2, dtype=np.float32)


class MotionProposer:
    def __init__(self, alpha=0.05, thresh=25.0, min_area=MIN_AREA,
                 max_frac=MAX_FRAC):
        self.alpha = alpha
        self.thresh = thresh
        self.min_area = min_area
        self.max_frac = max_frac
        self.bg = None

    def update(self, frame_rgb):
        """Return list of (x, y, w, h) for changed regions, then update bg."""
        g = _gray(frame_rgb)
        if self.bg is None:
            self.bg = g.copy()
            return []
        diff = np.abs(g - self.bg)
        mask = diff > self.thresh
        self.bg = (1 - self.alpha) * self.bg + self.alpha * g   # update after diff

        frame_area = g.shape[0] * g.shape[1]
        labels, n = ndimage.label(mask)
        boxes = []
        for sl in ndimage.find_objects(labels):
            ys, xs = sl
            x, y = xs.start, ys.start
            w, h = xs.stop - xs.start, ys.stop - ys.start
            area = int(mask[sl].sum())
            if area < self.min_area or area > self.max_frac * frame_area:
                continue
            boxes.append((int(x), int(y), int(w), int(h)))
        return boxes


def _clip_box(box, W, H):
    x, y, w, h = [int(round(v)) for v in box]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + max(0, w)), min(H, y + max(0, h))
    if x1 <= x0 or y1 <= y0:
        return None
    return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))


def _center(box):
    x, y, w, h = box
    return (x + w / 2.0, y + h / 2.0)


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0, x1 - x0), max(0, y1 - y0)
    inter = iw * ih
    den = aw * ah + bw * bh - inter
    return inter / den if den > 0 else 0.0


def _gap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    dx = max(bx - (ax + aw), ax - (bx + bw), 0)
    dy = max(by - (ay + ah), ay - (by + bh), 0)
    return max(dx, dy)


def _union(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = min(ax, bx), min(ay, by)
    x1, y1 = max(ax + aw, bx + bw), max(ay + ah, by + bh)
    return (x0, y0, x1 - x0, y1 - y0)


def _merge_boxes(boxes, merge_iou=0.08, merge_gap=4):
    """Merge overlapping or near-touching connected-component boxes."""
    boxes = [tuple(int(v) for v in b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out = []
        used = [False] * len(boxes)
        for i, b in enumerate(boxes):
            if used[i]:
                continue
            cur = b
            used[i] = True
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                if _iou(cur, boxes[j]) >= merge_iou or _gap(cur, boxes[j]) <= merge_gap:
                    cur = _union(cur, boxes[j])
                    used[j] = True
                    changed = True
            out.append(cur)
        boxes = out
    return boxes


def _expand_box(box, W, H, frac=0.25, min_pad=6):
    x, y, w, h = box
    px = max(int(round(w * frac)), int(min_pad))
    py = max(int(round(h * frac)), int(min_pad))
    return _clip_box((x - px, y - py, w + 2 * px, h + 2 * py), W, H)


def _block_sum(field, grid_w, grid_h):
    """Sum ``field`` over a ``grid_w`` x ``grid_h`` block grid via an integral
    image. Blocks tile the frame with near-uniform edges."""
    H, W = field.shape[:2]
    ii = np.zeros((H + 1, W + 1), dtype=np.float64)
    ii[1:, 1:] = field.cumsum(0).cumsum(1)
    xe = np.linspace(0, W, grid_w + 1).astype(int)
    ye = np.linspace(0, H, grid_h + 1).astype(int)
    x0, x1 = xe[:-1], xe[1:]
    y0, y1 = ye[:-1], ye[1:]
    bot = ii[y1][:, x1] - ii[y1][:, x0]
    top = ii[y0][:, x1] - ii[y0][:, x0]
    return bot - top


def _downsample_valid_mean(field, valid, grid_w):
    """Area-mean-downsample ``field`` over valid pixels to a ``grid_w``-wide
    grid. Cells with no valid source pixels read 0. Returns ``(grid, grid_h)``."""
    H, W = field.shape[:2]
    grid_h = max(1, int(round(grid_w * H / W)))
    valid_f = valid.astype(np.float64)
    num = _block_sum(field * valid_f, grid_w, grid_h)
    den = _block_sum(valid_f, grid_w, grid_h)
    out = np.zeros_like(num)
    np.divide(num, den, out=out, where=den > 0)
    return out, grid_h


def _encode_motion_field(diff, valid_mask, ref):
    """Pack the continuous motion field into a compact base64 uint8 grid.

    ``ref`` is the per-frame normalization reference: the 99.5th percentile of
    valid motion, floored at the configured diff threshold so a genuinely
    static frame stays cold instead of amplifying noise to full scale."""
    grid, grid_h = _downsample_valid_mean(diff, valid_mask, MOTION_FIELD_GRID_W)
    norm = np.clip(grid / max(ref, 1e-6), 0.0, 1.0)
    field_u8 = (norm * 255.0).astype(np.uint8)
    return {
        "w": MOTION_FIELD_GRID_W,
        "h": grid_h,
        "ref": round(float(ref), 2),
        "data": base64.b64encode(field_u8.tobytes()).decode("ascii"),
    }


def _gray_u8(frame_rgb):
    g = _gray(frame_rgb)
    if g.dtype == np.uint8:
        return g
    return np.clip(g, 0, 255).astype(np.uint8)


def _warp_valid_mask(shape, M, W, H):
    """Mask of destination pixels backed by real source content after a warp."""
    try:
        import cv2
    except Exception:
        return np.ones((H, W), dtype=bool)
    src = np.full(shape[:2], 255, dtype=np.uint8)
    valid = cv2.warpAffine(
        src, M, (W, H), flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    # Shrink by one pixel so interpolation at the overlap edge cannot become a
    # stable false component during camera pans.
    valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8),
                      iterations=1).astype(bool)
    return valid


def _warp_with_valid_mask(image, M, W, H, flags=None):
    """Warp an image and return pixels backed by real source image content."""
    try:
        import cv2
    except Exception:
        return image, np.ones((H, W), dtype=bool)

    if flags is None:
        flags = cv2.INTER_LINEAR
    warped = cv2.warpAffine(
        image, M, (W, H), flags=flags,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped, _warp_valid_mask(image.shape, M, W, H)


def _warp_mask(mask, M, W, H):
    try:
        import cv2
    except Exception:
        return np.zeros((H, W), dtype=bool)
    warped = cv2.warpAffine(
        mask.astype(np.uint8) * 255, M, (W, H), flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped > 0


def _stabilize_reference(prev_gray, gray, min_points=12):
    """Estimate the previous-to-current camera transform.

    Returns ``(transform, ok, valid_mask)``. The transform maps previous-frame
    coordinates to current-frame coordinates. ``valid_mask`` is false where a
    warp by the transform would have invented border pixels.
    """
    try:
        import cv2
    except Exception:
        return None, False, np.ones_like(gray, dtype=bool)

    p0 = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=250, qualityLevel=0.01, minDistance=7, blockSize=7)
    if p0 is None or len(p0) < min_points:
        return None, False, np.ones_like(gray, dtype=bool)
    p1, status, _err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None)
    if p1 is None or status is None:
        return None, False, np.ones_like(gray, dtype=bool)
    keep = status.reshape(-1).astype(bool)
    old = p0.reshape(-1, 2)[keep]
    new = p1.reshape(-1, 2)[keep]
    if len(old) < min_points:
        return None, False, np.ones_like(gray, dtype=bool)
    M, inliers = cv2.estimateAffinePartial2D(
        old, new, method=cv2.RANSAC, ransacReprojThreshold=3.0,
        maxIters=500, confidence=0.99)
    if M is None or inliers is None or int(inliers.sum()) < min_points:
        return None, False, np.ones_like(gray, dtype=bool)
    H, W = gray.shape[:2]
    return M, True, _warp_valid_mask(prev_gray.shape, M, W, H)


@dataclass
class MotionTrack:
    id: int
    bbox: tuple
    center: tuple
    velocity: tuple = (0.0, 0.0)
    hits: int = 1
    misses: int = 0
    age: int = 1
    state: str = "tentative"
    history: list = field(default_factory=list)


class MotionROITracker:
    """Signal-processing ROI tracker for promptable segmentation.

    It does not decide object type. It only emits stable, expanded boxes around
    residual motion so SAM2 can segment localized real pixels.
    """

    def __init__(self, alpha=0.03, diff_thresh=18.0, percentile=98.5,
                 min_area=8, max_frac=MAX_FRAC, stabilize=True,
                 morph_kernel=3, dilate_iter=1, merge_iou=0.08, merge_gap=5,
                 assoc_iou=0.05, gate_radius=80.0, promote_hits=2,
                 max_misses=4, expand_frac=DEFAULT_ROI_EXPAND, min_pad=8, max_rois=2,
                 prompt_min_hits=3, max_roi_frac=0.025,
                 screen_static_thresh=6.0, max_prompt_component_frac=0.006,
                 max_prompt_width_frac=0.14, max_prompt_height_frac=0.14,
                 max_prompt_aspect=4.5, max_prompt_component_area=3600,
                 max_prompt_width=160, max_prompt_height=96,
                 max_roi_area=12000, publish_motion_field=True):
        self.alpha = float(alpha)
        self.diff_thresh = float(diff_thresh)
        self.percentile = float(percentile)
        self.min_area = int(min_area)
        self.max_frac = float(max_frac)
        self.stabilize = bool(stabilize)
        self.morph_kernel = int(morph_kernel)
        self.dilate_iter = int(dilate_iter)
        self.merge_iou = float(merge_iou)
        self.merge_gap = int(merge_gap)
        self.assoc_iou = float(assoc_iou)
        self.gate_radius = float(gate_radius)
        self.promote_hits = int(promote_hits)
        self.max_misses = int(max_misses)
        self.expand_frac = float(expand_frac)
        self.min_pad = int(min_pad)
        self.max_rois = int(max_rois)
        self.prompt_min_hits = int(prompt_min_hits)
        self.max_roi_frac = float(max_roi_frac)
        self.screen_static_thresh = float(screen_static_thresh)
        self.max_prompt_component_frac = float(max_prompt_component_frac)
        self.max_prompt_width_frac = float(max_prompt_width_frac)
        self.max_prompt_height_frac = float(max_prompt_height_frac)
        self.max_prompt_aspect = float(max_prompt_aspect)
        self.max_prompt_component_area = int(max_prompt_component_area)
        self.max_prompt_width = int(max_prompt_width)
        self.max_prompt_height = int(max_prompt_height)
        self.max_roi_area = int(max_roi_area)
        # The downsampled motion-field heatmap only feeds the console; callers
        # without that view (the CLI) can skip its per-frame integral images.
        self.publish_motion_field = bool(publish_motion_field)
        self.prev_gray = None
        self.bg = None
        self.screen_bg = None
        self.tracks = []
        self._next_id = 0
        self.last = {
            "raw_boxes": [],
            "boxes": [],
            "rois": [],
            "tracks": [],
            "stabilized": False,
            "threshold": self.diff_thresh,
        }

    def update(self, frame_rgb):
        """Return expanded prompt ROIs as ``(x, y, w, h)`` boxes."""
        gray = _gray_u8(frame_rgb)
        gray_f = gray.astype(np.float32)
        H, W = gray.shape[:2]
        if self.prev_gray is None:
            self.prev_gray = gray.copy()
            self.bg = gray_f
            self.screen_bg = gray_f.copy()
            self.last = {**self.last, "raw_boxes": [], "boxes": [],
                         "rois": [], "tracks": [], "stabilized": False}
            return []

        M, stabilized, valid_mask = (
            _stabilize_reference(self.prev_gray, gray) if self.stabilize
            else (None, False, np.ones_like(gray, dtype=bool))
        )

        if M is not None:
            try:
                import cv2
                warped_bg, bg_valid = _warp_with_valid_mask(
                    self.bg, M, W, H, flags=cv2.INTER_LINEAR)
                valid_mask = valid_mask & bg_valid
                self.bg = warped_bg
                self.bg[~valid_mask] = gray_f[~valid_mask]
                raw_delta = np.abs(gray_f - self.prev_gray.astype(np.float32))
                screen_static = raw_delta <= self.screen_static_thresh
                warped_static = _warp_mask(screen_static, M, W, H)
                self.bg[warped_static] = gray_f[warped_static]
            except Exception:
                pass

        diff_world = np.abs(gray_f - self.bg)
        diff_screen = np.abs(gray_f - self.screen_bg)
        # A real independently moving object should differ from both the
        # camera-stabilized world background and the unwarped screen-space
        # background. The first rejects camera motion; the second rejects fixed
        # overlays/watermarks that otherwise look like world motion after
        # stabilization.
        diff = np.minimum(diff_world, diff_screen)
        valid_diff = diff[valid_mask]
        if valid_diff.size:
            p_thresh, p_field = np.percentile(valid_diff,
                                              (self.percentile, 99.5))
            thresh = max(self.diff_thresh, float(p_thresh))
            field_ref = max(self.diff_thresh, float(p_field))
        else:
            thresh = self.diff_thresh
            field_ref = self.diff_thresh
        mask = (diff > thresh) & valid_mask

        self.bg = (1.0 - self.alpha) * self.bg + self.alpha * gray_f
        self.bg[~valid_mask] = gray_f[~valid_mask]
        self.screen_bg = (1.0 - self.alpha) * self.screen_bg + self.alpha * gray_f
        self.prev_gray = gray.copy()

        raw = self._components(mask, W, H)
        boxes = _merge_boxes(raw, self.merge_iou, self.merge_gap)
        self._update_tracks(boxes, W, H)
        rois = self._prompt_rois(W, H)
        last = {
            "raw_boxes": [tuple(b) for b in raw],
            "boxes": [tuple(b) for b in boxes],
            "rois": [tuple(b) for b in rois],
            "tracks": self.track_rows(),
            "stabilized": bool(stabilized),
            "threshold": round(float(thresh), 2),
            "valid_ratio": round(float(valid_mask.mean()), 4),
        }
        if self.publish_motion_field:
            last["motion_field"] = _encode_motion_field(
                diff, valid_mask, field_ref)
        self.last = last
        return rois

    def _components(self, mask, W, H):
        try:
            import cv2
            m = mask.astype(np.uint8) * 255
            if self.morph_kernel > 1:
                k = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (self.morph_kernel, self.morph_kernel))
                m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
                if self.dilate_iter > 0:
                    m = cv2.dilate(m, k, iterations=self.dilate_iter)
            n, labels, stats, _cent = cv2.connectedComponentsWithStats(m, 8)
            boxes = []
            frame_area = W * H
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA])
                if area < self.min_area or area > self.max_frac * frame_area:
                    continue
                x = int(stats[i, cv2.CC_STAT_LEFT])
                y = int(stats[i, cv2.CC_STAT_TOP])
                w = int(stats[i, cv2.CC_STAT_WIDTH])
                h = int(stats[i, cv2.CC_STAT_HEIGHT])
                box = _clip_box((x, y, w, h), W, H)
                if box is not None:
                    boxes.append(box)
            return boxes
        except Exception:
            labels, _n = ndimage.label(mask)
            frame_area = W * H
            boxes = []
            for sl in ndimage.find_objects(labels):
                ys, xs = sl
                x, y = xs.start, ys.start
                w, h = xs.stop - xs.start, ys.stop - ys.start
                area = int(mask[sl].sum())
                if area < self.min_area or area > self.max_frac * frame_area:
                    continue
                box = _clip_box((x, y, w, h), W, H)
                if box is not None:
                    boxes.append(box)
            return boxes

    def _update_tracks(self, boxes, W, H):
        pairs = []
        for bi, b in enumerate(boxes):
            bc = _center(b)
            for ti, t in enumerate(self.tracks):
                pred = (t.center[0] + t.velocity[0], t.center[1] + t.velocity[1])
                dist = float(np.hypot(bc[0] - pred[0], bc[1] - pred[1]))
                iou = _iou(b, t.bbox)
                if iou >= self.assoc_iou or dist <= self.gate_radius:
                    pairs.append((-iou, dist, bi, ti))
        pairs.sort()
        used_b, used_t = set(), set()
        for _neg_iou, _dist, bi, ti in pairs:
            if bi in used_b or ti in used_t:
                continue
            used_b.add(bi)
            used_t.add(ti)
            self._associate(self.tracks[ti], boxes[bi], W, H)

        for ti, t in enumerate(self.tracks):
            if ti in used_t:
                continue
            self._miss(t, W, H)

        for bi, b in enumerate(boxes):
            if bi not in used_b:
                self._spawn(b)

        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]

    def _associate(self, t, box, W, H):
        old = t.center
        new = _center(box)
        vx, vy = new[0] - old[0], new[1] - old[1]
        t.velocity = (0.7 * vx + 0.3 * t.velocity[0],
                      0.7 * vy + 0.3 * t.velocity[1])
        # Smooth size and position without hiding abrupt true motion.
        sx = 0.35
        x = int(round((1 - sx) * box[0] + sx * t.bbox[0]))
        y = int(round((1 - sx) * box[1] + sx * t.bbox[1]))
        w = int(round((1 - sx) * box[2] + sx * t.bbox[2]))
        h = int(round((1 - sx) * box[3] + sx * t.bbox[3]))
        t.bbox = _clip_box((x, y, w, h), W, H) or box
        t.center = _center(t.bbox)
        t.hits += 1
        t.age += 1
        t.misses = 0
        if t.hits >= self.promote_hits:
            t.state = "confirmed"
        t.history.append([int(t.center[0]), int(t.center[1])])
        t.history = t.history[-30:]

    def _miss(self, t, W, H):
        cx = t.center[0] + t.velocity[0]
        cy = t.center[1] + t.velocity[1]
        x = int(round(cx - t.bbox[2] / 2.0))
        y = int(round(cy - t.bbox[3] / 2.0))
        moved = _clip_box((x, y, t.bbox[2], t.bbox[3]), W, H)
        if moved is not None:
            t.bbox = moved
            t.center = _center(moved)
        t.misses += 1
        t.age += 1
        t.history.append([int(t.center[0]), int(t.center[1])])
        t.history = t.history[-30:]

    def _spawn(self, box):
        c = _center(box)
        t = MotionTrack(id=self._next_id, bbox=box, center=c,
                        history=[[int(c[0]), int(c[1])]])
        self._next_id += 1
        self.tracks.append(t)

    def _prompt_rois(self, W, H):
        active = [t for t in self.tracks
                  if t.hits >= self.prompt_min_hits and t.misses <= 2]
        active.sort(key=lambda t: -self._prompt_score(t, W, H))
        rois = []
        for t in active:
            roi = _expand_box(t.bbox, W, H, self.expand_frac, self.min_pad)
            if self._prompt_ok(t, roi, W, H):
                rois.append(roi)
            if len(rois) >= self.max_rois:
                break
        return rois

    def _prompt_ok(self, t, roi, W, H):
        if roi is None:
            return False
        x, y, w, h = t.bbox
        area = max(1, w * h)
        aspect = max(w / max(1, h), h / max(1, w))
        max_area = max(self.max_prompt_component_area,
                       self.max_prompt_component_frac * W * H)
        max_width = max(self.max_prompt_width, self.max_prompt_width_frac * W)
        max_height = max(self.max_prompt_height, self.max_prompt_height_frac * H)
        if area > max_area:
            return False
        if w > max_width or h > max_height:
            return False
        if aspect > self.max_prompt_aspect:
            return False
        max_roi_area = max(self.max_roi_area, self.max_roi_frac * W * H)
        if roi[2] * roi[3] > max_roi_area:
            return False
        return True

    def _prompt_score(self, t, W, H):
        x, y, w, h = t.bbox
        cx, cy = _center(t.bbox)
        area = max(1, w * h)
        speed = float(np.hypot(t.velocity[0], t.velocity[1]))
        aspect = max(w / max(1, h), h / max(1, w))
        edge_margin = max(6, int(round(min(W, H) * 0.015)))
        edge = (x <= edge_margin or y <= edge_margin or
                x + w >= W - edge_margin or y + h >= H - edge_margin)
        edge_penalty = 18.0 if edge else 0.0
        top_overlay_penalty = max(0.0, (0.14 * H - cy) / max(1.0, 0.14 * H)) * 9.0
        lower_penalty = max(0.0, (cy / H) - 0.82) * 22.0
        oversize_penalty = max(0.0, area - 1800.0) / 110.0
        aspect_penalty = max(0.0, aspect - 3.0) * 4.0
        size_bonus = 8.0 * float(np.exp(-0.5 * (np.log(area / 700.0) ** 2)))
        speed_bonus = min(speed, 12.0) * 0.55
        static_penalty = 5.0 if speed < 0.4 and t.age > 2 else 0.0
        state_bonus = 5.0 if t.state == "confirmed" else 0.0
        return (state_bonus + 1.4 * t.hits - 6.0 * t.misses +
                size_bonus + speed_bonus - edge_penalty -
                top_overlay_penalty - lower_penalty - oversize_penalty -
                aspect_penalty - static_penalty)

    def track_rows(self):
        rows = []
        for t in self.tracks:
            rows.append({
                "id": int(t.id),
                "state": t.state,
                "bbox": [int(v) for v in t.bbox],
                "hits": int(t.hits),
                "misses": int(t.misses),
                "age": int(t.age),
                "velocity": [round(float(t.velocity[0]), 2),
                             round(float(t.velocity[1]), 2)],
                "path": list(t.history),
            })
        return rows
