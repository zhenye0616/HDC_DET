"""Information-quality diagnostics for binary segmentation masks.

This module deliberately does not alter masks or participate in the live
matching path.  It measures the native (pre-canonicalization) mask so offline
evaluation can distinguish recognition failures from masks that do not carry
enough shape information to identify an airframe.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class QualityConfig:
    """Thresholds used to mark a mask as information-qualified.

    ``min_largest_component_fraction`` is the fragmentation control.  A value
    of 0.9 means at least 90% of foreground pixels must belong to the largest
    8-connected component.  ``max_component_count`` can additionally impose a
    hard island limit; it is disabled by default because a strong primary
    component plus a few one-pixel segmentation islands can still be useful.
    """

    min_longest_side: int = 12
    min_largest_component_fraction: float = 0.90
    max_component_count: int | None = None

    def __post_init__(self) -> None:
        if self.min_longest_side < 1:
            raise ValueError("min_longest_side must be at least 1")
        if not 0.0 <= self.min_largest_component_fraction <= 1.0:
            raise ValueError(
                "min_largest_component_fraction must be between 0 and 1"
            )
        if self.max_component_count is not None and self.max_component_count < 1:
            raise ValueError("max_component_count must be at least 1 or None")


DEFAULT_QUALITY_CONFIG = QualityConfig()


def resolution_bin(longest_side: int) -> str:
    """Return a stable native-resolution bucket for a bbox longest side."""

    longest_side = int(longest_side)
    if longest_side <= 0:
        return "empty"
    if longest_side < 16:
        return "tiny_lt16"
    if longest_side < 32:
        return "small_16_31"
    if longest_side < 64:
        return "medium_32_63"
    return "large_ge64"


def _as_binary_2d(mask: Any) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {arr.shape}")
    return arr.astype(bool, copy=False)


def _shape_information_metrics(component: np.ndarray) -> dict[str, int | float]:
    """Describe how much native boundary detail one component preserves.

    These measurements are deliberately descriptive, not an acceptance gate.
    A compact silhouette can be a low-information segmentation blob, but it
    can also be a legitimate end-on view.  Callers must therefore keep visual
    review (or another independently validated policy) in the loop.

    ``boundary_complexity`` normalizes the count of 8-neighbour boundary
    pixels by the square root of component area.  It grows when a mask keeps
    more outline detail than a compact blob of similar area.  ``solidity`` is
    component area divided by the rasterized convex-hull area; values near one
    describe a nearly convex shape, while lower values retain larger notches
    or appendages.
    """

    component = np.asarray(component, dtype=bool)
    component_area = int(np.count_nonzero(component))
    if component_area == 0:
        return {
            "largest_component_boundary_pixel_count": 0,
            "largest_component_boundary_fraction": 0.0,
            "largest_component_boundary_complexity": 0.0,
            "largest_component_convex_hull_area": 0,
            "largest_component_solidity": 0.0,
        }

    eroded = cv2.erode(
        component.astype(np.uint8, copy=False),
        np.ones((3, 3), dtype=np.uint8),
        iterations=1,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool, copy=False)
    boundary = component & ~eroded
    boundary_count = int(np.count_nonzero(boundary))

    # Boundary pixels contain every extreme point, so using them instead of
    # the whole component keeps the convex-hull operation cheap on large masks.
    ys, xs = np.nonzero(boundary)
    points = np.column_stack((xs, ys)).astype(np.int32, copy=False)
    hull = cv2.convexHull(points)
    hull_mask = np.zeros(component.shape, dtype=np.uint8)
    cv2.fillConvexPoly(hull_mask, hull, 1)
    hull_area = int(np.count_nonzero(hull_mask))
    # OpenCV also rasterizes one- and two-point degenerate hulls.  Keep this
    # guard explicit so solidity remains finite for every non-empty mask.
    hull_area = max(hull_area, component_area)

    return {
        "largest_component_boundary_pixel_count": boundary_count,
        "largest_component_boundary_fraction": float(
            boundary_count / component_area
        ),
        "largest_component_boundary_complexity": float(
            boundary_count / math.sqrt(component_area)
        ),
        "largest_component_convex_hull_area": hull_area,
        "largest_component_solidity": float(component_area / hull_area),
    }


def analyze_mask(
    mask: Any,
    config: QualityConfig | None = None,
    *,
    min_longest_side: int | None = None,
    min_largest_component_fraction: float | None = None,
    max_component_count: int | None = None,
) -> dict[str, Any]:
    """Measure a binary mask and return a JSON-serializable quality report.

    The keyword thresholds are a convenience for callers that do not need a
    reusable :class:`QualityConfig`.  They override values from ``config``.
    ``max_component_count`` only overrides the config when it is non-``None``;
    pass a config with ``max_component_count=None`` to explicitly disable it.
    """

    base = config or DEFAULT_QUALITY_CONFIG
    cfg = QualityConfig(
        min_longest_side=(
            base.min_longest_side
            if min_longest_side is None
            else int(min_longest_side)
        ),
        min_largest_component_fraction=(
            base.min_largest_component_fraction
            if min_largest_component_fraction is None
            else float(min_largest_component_fraction)
        ),
        max_component_count=(
            base.max_component_count
            if max_component_count is None
            else int(max_component_count)
        ),
    )

    binary = _as_binary_2d(mask)
    image_h, image_w = (int(binary.shape[0]), int(binary.shape[1]))
    area = int(np.count_nonzero(binary))

    if area == 0:
        reasons = ["empty"]
        return {
            "image_width": image_w,
            "image_height": image_h,
            "bbox_x": None,
            "bbox_y": None,
            "bbox_width": 0,
            "bbox_height": 0,
            "bbox_w": 0,
            "bbox_h": 0,
            "bbox_longest_side": 0,
            "native_bbox": None,
            "area": 0,
            "component_count": 0,
            "largest_component_area": 0,
            "largest_component_fraction": 0.0,
            "largest_component_boundary_pixel_count": 0,
            "largest_component_boundary_fraction": 0.0,
            "largest_component_boundary_complexity": 0.0,
            "largest_component_convex_hull_area": 0,
            "largest_component_solidity": 0.0,
            "fill_ratio": 0.0,
            "border_touches": {
                "top": False,
                "right": False,
                "bottom": False,
                "left": False,
            },
            "border_touch_count": 0,
            "touches_border": False,
            "resolution_bin": "empty",
            "qualified": False,
            "qualification_reasons": reasons,
        }

    ys, xs = np.nonzero(binary)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bbox_w, bbox_h = x1 - x0 + 1, y1 - y0 + 1
    longest = max(bbox_w, bbox_h)

    # Eight-connectivity treats diagonally adjoining segmentation pixels as
    # one object, which is the useful interpretation for raster silhouettes.
    label_count, labels = cv2.connectedComponents(
        binary.astype(np.uint8, copy=False), connectivity=8
    )
    # OpenCV includes the background as label zero.
    component_count = int(label_count - 1)
    component_areas = np.bincount(labels.ravel())[1:]
    largest_area = int(component_areas.max()) if component_areas.size else 0
    largest_fraction = float(largest_area / area)
    largest_label = int(np.argmax(component_areas) + 1)
    shape_information = _shape_information_metrics(labels == largest_label)

    touches = {
        "top": bool(np.any(binary[0, :])),
        "right": bool(np.any(binary[:, -1])),
        "bottom": bool(np.any(binary[-1, :])),
        "left": bool(np.any(binary[:, 0])),
    }
    touch_count = sum(int(v) for v in touches.values())

    reasons: list[str] = []
    if longest < cfg.min_longest_side:
        reasons.append("below_min_longest_side")
    if largest_fraction < cfg.min_largest_component_fraction:
        reasons.append("fragmented")
    if (
        cfg.max_component_count is not None
        and component_count > cfg.max_component_count
    ):
        reasons.append("too_many_components")

    report = {
        "image_width": image_w,
        "image_height": image_h,
        "bbox_x": x0,
        "bbox_y": y0,
        "bbox_width": bbox_w,
        "bbox_height": bbox_h,
        "bbox_w": bbox_w,
        "bbox_h": bbox_h,
        "bbox_longest_side": longest,
        "native_bbox": [x0, y0, bbox_w, bbox_h],
        "area": area,
        "component_count": component_count,
        "largest_component_area": largest_area,
        "largest_component_fraction": largest_fraction,
        "fill_ratio": float(area / (bbox_w * bbox_h)),
        "border_touches": touches,
        "border_touch_count": touch_count,
        "touches_border": bool(touch_count),
        "resolution_bin": resolution_bin(longest),
        "qualified": not reasons,
        "qualification_reasons": reasons,
    }
    report.update(shape_information)
    return report


# Descriptive aliases keep call sites readable and make this small module easy
# to use without coupling callers to one preferred verb.
measure_mask_quality = analyze_mask
mask_quality_report = analyze_mask


__all__ = [
    "DEFAULT_QUALITY_CONFIG",
    "QualityConfig",
    "analyze_mask",
    "mask_quality_report",
    "measure_mask_quality",
    "resolution_bin",
]
