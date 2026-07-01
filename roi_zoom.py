"""Pluggable ROI upscalers for the crop-zoom SAM2 path.

Pure image-in/image-out: callers derive the applied scale from output/input
shapes. Select a backend with HDC_SR_BACKEND (default "lanczos"); an
unavailable backend warns and falls back to Lanczos interpolation.
"""
import os
import warnings

import numpy as np
from PIL import Image


class LanczosUpscaler:
    """Interpolation-only zoom: faithful to real pixels, no hallucination."""

    def __init__(self, scale=4, max_long_side=1024):
        self.scale = float(scale)
        self.max_long_side = int(max_long_side)

    def upscale(self, crop_rgb):
        h, w = crop_rgb.shape[:2]
        long_side = max(h, w)
        scale = min(self.scale, self.max_long_side / long_side)
        if scale <= 1.0:
            return crop_rgb
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        img = Image.fromarray(crop_rgb).resize((nw, nh), Image.LANCZOS)
        return np.asarray(img)


class RealESRGANUpscaler:
    """Learned x4 SR. Optional: requires the realesrgan package and weights."""

    def __init__(self, max_long_side=1024):
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer

        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                        num_block=23, num_grow_ch=32, scale=4)
        self._upsampler = RealESRGANer(
            scale=4,
            model_path=os.environ.get(
                "HDC_SR_WEIGHTS", "weights/RealESRGAN_x4plus.pth"),
            model=model,
        )
        self._cap = LanczosUpscaler(scale=1, max_long_side=max_long_side)
        self.max_long_side = int(max_long_side)

    def upscale(self, crop_rgb):
        h, w = crop_rgb.shape[:2]
        if max(h, w) >= self.max_long_side:
            return crop_rgb
        out, _ = self._upsampler.enhance(crop_rgb, outscale=4)
        if max(out.shape[:2]) > self.max_long_side:
            scale = self.max_long_side / max(out.shape[:2])
            img = Image.fromarray(out).resize(
                (max(1, round(out.shape[1] * scale)),
                 max(1, round(out.shape[0] * scale))), Image.LANCZOS)
            out = np.asarray(img)
        return out


def build_upscaler(max_long_side=1024):
    """Backend from HDC_SR_BACKEND; any failure falls back to Lanczos."""
    backend = os.environ.get("HDC_SR_BACKEND", "lanczos").lower()
    if backend == "realesrgan":
        try:
            return RealESRGANUpscaler(max_long_side=max_long_side)
        except Exception as exc:
            warnings.warn(
                f"realesrgan upscaler unavailable ({exc}); using Lanczos")
    elif backend != "lanczos":
        warnings.warn(f"unknown HDC_SR_BACKEND={backend!r}; using Lanczos")
    return LanczosUpscaler(max_long_side=max_long_side)
