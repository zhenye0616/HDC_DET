import numpy as np
from make_demo_scenes import sky_clear, sky_overcast, apply_fog


def test_sky_clear_shape_dtype_deterministic():
    a = sky_clear(320, 180, np.random.default_rng(1))
    b = sky_clear(320, 180, np.random.default_rng(1))
    assert a.shape == (180, 320, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b)
    # blue-ish: blue channel dominates on average
    assert a[..., 2].mean() > a[..., 0].mean()


def test_sky_overcast_is_gray_and_smooth():
    a = sky_overcast(320, 180, np.random.default_rng(2))
    assert a.shape == (180, 320, 3) and a.dtype == np.uint8
    # near-achromatic: channel means within 12 of each other
    means = a.reshape(-1, 3).mean(0)
    assert means.max() - means.min() < 12


def test_apply_fog_pulls_toward_gray():
    dark = np.zeros((64, 64, 3), np.uint8)
    fogged = apply_fog(dark, 0.6)
    assert fogged.mean() > 100          # blacks lifted
    full = apply_fog(dark, 1.0)
    assert abs(float(full.mean()) - 207) < 6   # ~fog color
