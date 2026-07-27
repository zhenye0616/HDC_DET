import numpy as np
import pytest

from hdc_det.hdc import normalize_mask
from hdc_det.shape_descriptor import (
    DESCRIPTOR_DIM,
    DescriptorConfig,
    canonicalize_mask,
    describe_mask,
    descriptor_similarity,
    mask_similarity,
)


def _embed(shape: np.ndarray, canvas_shape=(100, 120), offset=(0, 0)):
    canvas = np.zeros(canvas_shape, dtype=bool)
    y, x = offset
    h, w = shape.shape
    canvas[y:y + h, x:x + w] = shape
    return canvas


def _airframe_shape():
    """Small asymmetric planform with wings, fuselage, and two fins."""
    shape = np.zeros((20, 30), dtype=bool)
    shape[8:12, 2:28] = True
    shape[5:15, 13:17] = True
    shape[4:8, 4:9] = True
    shape[12:16, 4:9] = True
    return shape


def test_descriptor_is_translation_and_scale_canonicalized():
    shape = _airframe_shape()
    translated = _embed(shape, offset=(7, 11))
    translated_again = _embed(shape, offset=(61, 77))
    scaled = _embed(np.kron(shape, np.ones((2, 2), dtype=bool)),
                    canvas_shape=(100, 120), offset=(19, 31))

    first = describe_mask(translated)
    second = describe_mask(translated_again)
    large = describe_mask(scaled)

    np.testing.assert_array_equal(first, second)
    assert descriptor_similarity(first, second) == pytest.approx(1.0)
    # Integer upscaling can move a few thresholded edge pixels because the
    # production canonicalizer uses bilinear resize, but the normalized shape
    # remains effectively identical.
    assert descriptor_similarity(first, large) > 0.998


def test_boundary_descriptor_reacts_more_than_filled_mask_cosine():
    base = np.zeros((48, 64), dtype=bool)
    base[10:38, 8:56] = True
    notched = base.copy()
    # A narrow notch changes little filled area but adds two long contour
    # segments and moves the local signed-distance field.
    notched[10:30, 30:34] = False

    filled_a = normalize_mask(base)
    filled_b = normalize_mask(notched)
    filled_cosine = float(np.dot(filled_a, filled_b))
    boundary_cosine = mask_similarity(base, notched)

    assert filled_cosine > 0.95
    assert boundary_cosine < filled_cosine - 0.05


def test_descriptor_is_deterministic_float32_and_unit_norm():
    mask = _embed(_airframe_shape(), offset=(27, 43))

    first = describe_mask(mask)
    second = describe_mask(mask.copy())

    assert first.dtype == np.float32
    assert first.shape == (DESCRIPTOR_DIM,)
    np.testing.assert_array_equal(first, second)
    assert np.linalg.norm(first) == pytest.approx(1.0, abs=2e-6)
    assert descriptor_similarity(first, first) == pytest.approx(1.0)


def test_empty_masks_follow_existing_none_contract():
    empty = np.zeros((20, 30), dtype=bool)
    nonempty = empty.copy()
    nonempty[4:10, 7:20] = True

    assert canonicalize_mask(empty) is None
    assert describe_mask(empty) is None
    assert mask_similarity(empty, nonempty) is None
    assert mask_similarity(nonempty, empty) is None


@pytest.mark.parametrize("mask, error", [
    (np.zeros((2, 3, 1), dtype=bool), ValueError),
    (np.array([[0.0, np.nan]], dtype=np.float32), ValueError),
    (np.array([[0, 1, 2]], dtype=np.uint8), ValueError),
    (np.array([[0, -1]], dtype=np.int8), ValueError),
    (np.array([["", "x"]]), TypeError),
])
def test_invalid_or_ambiguous_masks_are_rejected(mask, error):
    with pytest.raises(error):
        describe_mask(mask)


def test_numeric_binary_masks_are_supported():
    mask = np.zeros((18, 22), dtype=np.uint8)
    mask[4:14, 3:19] = 255

    np.testing.assert_array_equal(describe_mask(mask), describe_mask(mask > 0))


def test_config_and_similarity_inputs_are_validated():
    with pytest.raises(ValueError, match="positive"):
        DescriptorConfig(distance_clip=0)
    with pytest.raises(ValueError, match="non-negative"):
        DescriptorConfig(fill_weight=-0.1)
    with pytest.raises(ValueError, match="at least one"):
        DescriptorConfig(distance_weight=0, orientation_weight=0,
                         fill_weight=0)

    valid = describe_mask(_airframe_shape())
    with pytest.raises(ValueError, match="shapes must match"):
        descriptor_similarity(valid, valid[:-1])
    with pytest.raises(ValueError, match="non-zero norm"):
        descriptor_similarity(valid, np.zeros_like(valid))
