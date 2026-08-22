"""Boundary-sensitive descriptors for canonical silhouette masks.

This module is intentionally independent of :mod:`hdc_det.hdc.Bank`.  It is
an experimental replacement feature, not a live-bank format.  It reuses the
production ``normalize_mask`` function so construction and query masks keep
the current bbox-crop, aspect-resize, centering, and binarization contract.

The descriptor contains three L2-normalized feature groups:

``signed_distance``
    A clipped signed distance field (positive inside the silhouette).  Moving
    a boundary changes values on both sides of that boundary, unlike a filled
    mask where only the moved pixels change.
``contour_orientation``
    X/Y components of the signed-distance gradient, concentrated in a narrow
    boundary band.  These encode local contour direction without extracting
    or ordering contour points.
``fill``
    The canonical binary silhouette at low weight.  This retains coarse mass
    and aspect information while preventing filled-area overlap from
    dominating the comparison.

Each group is normalized before weighting.  Consequently, the cosine between
two descriptors is exactly the configured weighted sum of the three group
cosines (apart from float32 roundoff).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from hdc_det.hdc import CANON, normalize_mask


DESCRIPTOR_VERSION = "boundary_v1"
DESCRIPTOR_CHANNELS = 4
DESCRIPTOR_DIM = DESCRIPTOR_CHANNELS * CANON * CANON


@dataclass(frozen=True)
class DescriptorConfig:
    """Parameters whose values define a boundary descriptor schema.

    Weights are non-negative relative weights and are normalized to sum to
    one.  At least one weight must be positive.  ``distance_clip`` limits how
    far a pixel can influence the signed-distance channel, while
    ``boundary_sigma`` controls the contour-orientation band width in pixels.
    """

    distance_clip: float = 8.0
    boundary_sigma: float = 2.0
    distance_weight: float = 0.50
    orientation_weight: float = 0.40
    fill_weight: float = 0.10

    def __post_init__(self) -> None:
        scalars = {
            "distance_clip": self.distance_clip,
            "boundary_sigma": self.boundary_sigma,
            "distance_weight": self.distance_weight,
            "orientation_weight": self.orientation_weight,
            "fill_weight": self.fill_weight,
        }
        for name, value in scalars.items():
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.distance_clip <= 0:
            raise ValueError("distance_clip must be positive")
        if self.boundary_sigma <= 0:
            raise ValueError("boundary_sigma must be positive")
        raw_weights = (float(self.distance_weight),
                       float(self.orientation_weight),
                       float(self.fill_weight))
        if any(weight < 0 for weight in raw_weights):
            raise ValueError("descriptor weights must be non-negative")
        if sum(raw_weights) <= 0:
            raise ValueError("at least one descriptor weight must be positive")

    @property
    def weights(self) -> tuple[float, float, float]:
        """Normalized ``(distance, orientation, fill)`` weights."""
        raw = (float(self.distance_weight), float(self.orientation_weight),
               float(self.fill_weight))
        total = sum(raw)
        return tuple(weight / total for weight in raw)


DEFAULT_CONFIG = DescriptorConfig()


def _validated_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Return a 2-D bool mask or raise for ambiguous mask input.

    Boolean masks and numeric two-level masks with zero background are
    accepted (for example, 0/1 and 0/255).  A constant positive mask is also
    valid.  Soft probability maps, label maps, negative values, NaNs, and
    non-numeric arrays are rejected rather than being silently interpreted as
    foreground.
    """
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"mask must be a 2-D array, got shape {array.shape}")
    if array.dtype.kind not in "buif":
        raise TypeError("mask must have a boolean or real numeric dtype")
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError("mask must contain only finite values")
    if array.size == 0:
        return np.zeros(array.shape, dtype=bool)

    values = np.unique(array)
    if np.any(values < 0):
        raise ValueError("mask values must be non-negative")
    foreground_values = values[values != 0]
    if len(foreground_values) > 1:
        raise ValueError(
            "mask must be binary: expected zero and at most one foreground "
            "value"
        )
    return array != 0


def canonicalize_mask(mask: np.ndarray) -> np.ndarray | None:
    """Validate and canonicalize a mask to a bool ``(64, 64)`` image.

    This calls the production :func:`hdc_det.hdc.normalize_mask` rather than
    duplicating its resize logic.  ``None`` is returned for a mask with no
    foreground pixels.
    """
    binary = _validated_binary_mask(mask)
    normalized = normalize_mask(binary)
    if normalized is None:
        return None
    return normalized.reshape(CANON, CANON) > 0


def _unit(vector: np.ndarray, *, name: str) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError(f"{name} feature group has zero or invalid norm")
    return vector / np.float32(norm)


def _padded_signed_distance(mask: np.ndarray) -> np.ndarray:
    """Return a one-pixel-padded signed Euclidean distance field.

    Canonicalization makes a silhouette touch the canvas on its longest axis.
    Keeping the padding through the gradient calculation preserves contour
    normals at those touching tips/edges.  OpenCV's precise L2 transform also
    avoids the directional artifacts of a small chamfer mask.
    """
    foreground = np.pad(mask.astype(np.uint8), 1, constant_values=0)
    inside = cv2.distanceTransform(
        foreground, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    outside = cv2.distanceTransform(
        (foreground == 0).astype(np.uint8),
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE,
    )
    return (inside - outside).astype(np.float32)


def describe_canonical_mask(
    canonical: np.ndarray,
    config: DescriptorConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Describe a non-empty canonical bool mask as a unit float32 vector.

    ``canonical`` must already be exactly ``(CANON, CANON)`` and binary.  Most
    callers should use :func:`describe_mask`, which performs input validation
    and canonicalization first.
    """
    binary = _validated_binary_mask(canonical)
    if binary.shape != (CANON, CANON):
        raise ValueError(
            f"canonical mask must have shape {(CANON, CANON)}, "
            f"got {binary.shape}"
        )
    if not binary.any():
        raise ValueError("canonical mask must contain foreground pixels")

    padded_signed_distance = _padded_signed_distance(binary)
    signed_distance = padded_signed_distance[1:-1, 1:-1]
    clipped_distance = np.clip(
        signed_distance / np.float32(config.distance_clip), -1.0, 1.0
    ).astype(np.float32)

    # The gradient points from outside (negative) to inside (positive), so
    # its direction is consistent for every closed silhouette contour.
    gradient_x = cv2.Sobel(
        padded_signed_distance, cv2.CV_32F, 1, 0, ksize=3,
        borderType=cv2.BORDER_REPLICATE,
    )[1:-1, 1:-1]
    gradient_y = cv2.Sobel(
        padded_signed_distance, cv2.CV_32F, 0, 1, ksize=3,
        borderType=cv2.BORDER_REPLICATE,
    )[1:-1, 1:-1]
    magnitude = np.hypot(gradient_x, gradient_y).astype(np.float32)
    normal_x = np.divide(
        gradient_x, magnitude,
        out=np.zeros_like(gradient_x), where=magnitude > 1e-6,
    )
    normal_y = np.divide(
        gradient_y, magnitude,
        out=np.zeros_like(gradient_y), where=magnitude > 1e-6,
    )
    boundary_band = np.exp(
        -np.abs(signed_distance) / np.float32(config.boundary_sigma)
    ).astype(np.float32)
    orientation = np.stack(
        (normal_x * boundary_band, normal_y * boundary_band)
    ).astype(np.float32)

    distance_group = _unit(clipped_distance.ravel(), name="distance")
    orientation_group = _unit(orientation.ravel(), name="orientation")
    fill_group = _unit(binary.astype(np.float32).ravel(), name="fill")

    distance_weight, orientation_weight, fill_weight = config.weights
    descriptor = np.concatenate((
        np.sqrt(np.float32(distance_weight)) * distance_group,
        np.sqrt(np.float32(orientation_weight)) * orientation_group,
        np.sqrt(np.float32(fill_weight)) * fill_group,
    )).astype(np.float32)
    # Every non-zero group is unit norm and the weights sum to one.  The final
    # normalization removes only float32 accumulation error and makes the
    # storage/query invariant explicit.
    descriptor = _unit(descriptor, name="descriptor")
    if descriptor.shape != (DESCRIPTOR_DIM,):
        raise AssertionError("internal descriptor layout does not match schema")
    return descriptor


def describe_mask(
    mask: np.ndarray,
    config: DescriptorConfig = DEFAULT_CONFIG,
) -> np.ndarray | None:
    """Return a boundary descriptor, or ``None`` for an empty mask."""
    canonical = canonicalize_mask(mask)
    if canonical is None:
        return None
    return describe_canonical_mask(canonical, config)


def descriptor_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Return the exact cosine similarity between two descriptor vectors.

    The function deliberately performs no kernel squash or random projection.
    It accepts stored float32/float16 descriptors, validates their shape and
    values, and normalizes at comparison time so minor storage roundoff cannot
    alter the score definition.
    """
    a = np.asarray(left, dtype=np.float32)
    b = np.asarray(right, dtype=np.float32)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("descriptors must be one-dimensional")
    if a.shape != b.shape:
        raise ValueError(
            f"descriptor shapes must match, got {a.shape} and {b.shape}"
        )
    if a.shape != (DESCRIPTOR_DIM,):
        raise ValueError(
            f"descriptor must have shape {(DESCRIPTOR_DIM,)}, got {a.shape}"
        )
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("descriptors must contain only finite values")
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a <= 0 or norm_b <= 0:
        raise ValueError("descriptors must have non-zero norm")
    similarity = float(np.dot(a, b) / (norm_a * norm_b))
    return float(np.clip(similarity, -1.0, 1.0))


def mask_similarity(
    left: np.ndarray,
    right: np.ndarray,
    config: DescriptorConfig = DEFAULT_CONFIG,
) -> float | None:
    """Canonicalize, describe, and exactly compare two masks.

    ``None`` is returned when either mask is empty, mirroring the existing HDC
    query contract.
    """
    left_descriptor = describe_mask(left, config)
    right_descriptor = describe_mask(right, config)
    if left_descriptor is None or right_descriptor is None:
        return None
    return descriptor_similarity(left_descriptor, right_descriptor)
