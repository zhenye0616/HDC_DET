import warnings

import numpy as np

from roi_zoom import LanczosUpscaler, build_upscaler


def _gradient_crop(h, w):
    x = np.linspace(0, 255, w, dtype=np.float32)
    crop = np.repeat(x[None, :], h, axis=0).astype(np.uint8)
    return np.stack([crop] * 3, axis=-1)


def test_lanczos_upscales_by_scale_factor():
    up = LanczosUpscaler(scale=4, max_long_side=1024)
    out = up.upscale(_gradient_crop(30, 40))
    assert out.shape == (120, 160, 3)
    assert out.dtype == np.uint8
    # interpolation preserves the horizontal gradient's endpoints
    assert int(out[60, 0, 0]) < 10
    assert int(out[60, -1, 0]) > 245


def test_lanczos_caps_at_max_long_side():
    up = LanczosUpscaler(scale=4, max_long_side=1024)
    out = up.upscale(_gradient_crop(400, 600))
    assert max(out.shape[:2]) == 1024
    # aspect ratio preserved
    assert abs(out.shape[0] / out.shape[1] - 400 / 600) < 0.01


def test_lanczos_returns_large_crops_unchanged():
    up = LanczosUpscaler(scale=4, max_long_side=1024)
    crop = _gradient_crop(800, 1200)
    out = up.upscale(crop)
    assert out is crop


def test_build_upscaler_defaults_to_lanczos(monkeypatch):
    monkeypatch.delenv("HDC_SR_BACKEND", raising=False)
    assert isinstance(build_upscaler(), LanczosUpscaler)


def test_build_upscaler_falls_back_to_lanczos_on_bad_backend(monkeypatch):
    monkeypatch.setenv("HDC_SR_BACKEND", "realesrgan")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        up = build_upscaler()
    assert isinstance(up, LanczosUpscaler)
    assert any("realesrgan" in str(w.message).lower() for w in caught)
