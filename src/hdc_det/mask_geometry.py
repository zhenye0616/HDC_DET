"""Frame-space geometry extracted from segmentation masks."""

import numpy as np


def mask_bbox(mask):
    """Return ``[x, y, width, height]`` for a mask, or ``None`` if empty."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max() - xs.min() + 1),
        int(ys.max() - ys.min() + 1),
    ]


def mask_polygon(mask, max_pts=48):
    """Return a simplified boundary polygon, with a cv2-free fallback."""
    try:
        import cv2

        image = mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return []
        contour = max(contours, key=cv2.contourArea)
        epsilon = 0.01 * cv2.arcLength(contour, True)
        contour = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(contour) > max_pts:
            contour = contour[:: max(1, len(contour) // max_pts)]
        return [[int(x), int(y)] for x, y in contour]
    except Exception:
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            return []
        x0, x1 = int(xs.min()), int(xs.max())
        top, bottom = [], []
        step = max(1, (x1 - x0) // max_pts)
        for x in range(x0, x1 + 1, step):
            column = np.nonzero(mask[:, x])[0]
            if len(column):
                top.append([int(x), int(column.min())])
                bottom.append([int(x), int(column.max())])
        return top + bottom[::-1]
