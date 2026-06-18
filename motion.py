"""Cheap pre-SAM region proposer: frame differencing vs a running background
-> connected components -> bounding boxes. numpy + scipy.ndimage only.
"""
import numpy as np
from scipy import ndimage

from evalcore import MIN_AREA, MAX_FRAC


def _gray(frame):
    return frame[..., :3].mean(axis=2)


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
