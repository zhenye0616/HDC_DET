"""Frame sources for temporal video ingestion.

Public readers yield ``(source_index, rgb_uint8_frame)``. This module stays
torch-free; OpenCV is imported only by the video reader.
"""
import os
import re
import warnings

import numpy as np
from PIL import Image, UnidentifiedImageError


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def natural_key(path):
    name = os.path.basename(str(path))
    return [int(p) if p.isdigit() else p.lower()
            for p in re.split(r"(\d+)", name)]


def sorted_image_paths(path):
    files = []
    for name in os.listdir(path):
        full = os.path.join(path, name)
        if os.path.isfile(full) and os.path.splitext(name)[1].lower() in IMAGE_EXTS:
            files.append(full)
    return sorted(files, key=natural_key)


def resized_shape(height, width, max_long_side=1024):
    if max_long_side is None or max_long_side <= 0:
        return int(height), int(width)
    long_side = max(int(height), int(width))
    if long_side <= max_long_side:
        return int(height), int(width)
    scale = float(max_long_side) / float(long_side)
    return max(1, round(height * scale)), max(1, round(width * scale))


def sampled_indices(total_frames, native_fps, fps=None, start=None, end=None,
                    max_frames=None):
    if total_frames is None or total_frames < 0:
        total_frames = 0
    total_frames = int(total_frames)
    if total_frames == 0:
        return []
    native_fps = float(native_fps or 0.0)
    if native_fps <= 0:
        native_fps = 1.0
    start_t = max(0.0, float(start or 0.0))
    end_t = None if end is None else max(start_t, float(end))
    start_idx = min(total_frames, int(np.floor(start_t * native_fps)))
    if end_t is None:
        stop_idx = total_frames
    else:
        stop_idx = min(total_frames, int(np.ceil(end_t * native_fps)))
    if stop_idx <= start_idx:
        return []

    if fps is None or float(fps) <= 0 or float(fps) >= native_fps:
        indices = list(range(start_idx, stop_idx))
    else:
        step = 1.0 / float(fps)
        times = np.arange(start_t, end_t if end_t is not None
                          else stop_idx / native_fps, step)
        indices = []
        seen = set()
        for t in times:
            idx = int(round(t * native_fps))
            if start_idx <= idx < stop_idx and idx not in seen:
                indices.append(idx)
                seen.add(idx)

    if max_frames is not None:
        indices = indices[:max(0, int(max_frames))]
    return indices


def maybe_resize(frame, max_long_side=1024):
    h, w = frame.shape[:2]
    nh, nw = resized_shape(h, w, max_long_side)
    if (nh, nw) == (h, w):
        return frame
    return np.asarray(Image.fromarray(frame).resize((nw, nh), Image.BILINEAR))


def resize_to(frame, width, height):
    if frame.shape[0] == height and frame.shape[1] == width:
        return frame
    return np.asarray(Image.fromarray(frame).resize((width, height),
                                                   Image.BILINEAR))


def uniform_size_frames(indexed_frames, max_long_side=1024, warn=None):
    warn = warnings.warn if warn is None else warn
    target = None
    for index, frame in indexed_frames:
        frame = maybe_resize(frame, max_long_side)
        h, w = frame.shape[:2]
        if target is None:
            target = (w, h)
        elif (w, h) != target:
            warn(f"frame {index} has size {w}x{h}; resizing to "
                 f"{target[0]}x{target[1]}")
            frame = resize_to(frame, target[0], target[1])
        yield index, frame


def frames_from_dir(path, max_long_side=1024, indices=None):
    if not os.path.isdir(path):
        raise ValueError(f"frames_dir does not exist or is not a directory: {path}")

    selected = None if indices is None else {int(index) for index in indices}

    def read_images():
        for i, p in enumerate(sorted_image_paths(path)):
            # Apply sampling before Image.open so a bounded frames_dir job
            # does not decode every file only to discard most of them.
            if selected is not None and i not in selected:
                continue
            try:
                img = Image.open(p).convert("RGB")
            except (OSError, UnidentifiedImageError) as e:
                warnings.warn(f"skipping undecodable image {p}: {e}")
                continue
            yield i, np.asarray(img)

    return uniform_size_frames(read_images(), max_long_side=max_long_side)


def video_info(path):
    try:
        import cv2
    except ImportError as e:
        raise RuntimeError("OpenCV (cv2) is required for video input") from e
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"could not open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    return {
        "fps": fps if fps > 0 else None,
        "frame_count": total,
        "width": width if width > 0 else None,
        "height": height if height > 0 else None,
    }


def frames_from_video(path, fps=None, start=None, end=None, max_frames=None,
                      max_long_side=1024):
    try:
        import cv2
    except ImportError as e:
        raise RuntimeError("OpenCV (cv2) is required for video input") from e
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"could not open video: {path}")
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 1.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    indices = sampled_indices(total, native_fps, fps=fps, start=start, end=end,
                              max_frames=max_frames)

    # Random-access seeks force a re-decode from the nearest keyframe, so
    # nearby indices are reached by grab()-ing forward instead; only large or
    # backward jumps fall back to a positional seek.
    max_grab_gap = 64

    def read_video():
        pos = None   # source index the decoder will return next, if known
        try:
            for idx in indices:
                if pos is None or idx < pos or idx - pos > max_grab_gap:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    pos = idx
                while pos < idx and cap.grab():
                    pos += 1
                ok, frame = (cap.read() if pos == idx else (False, None))
                if not ok:
                    warnings.warn(f"skipping undecodable video frame {idx}")
                    pos = None
                    continue
                pos = idx + 1
                yield idx, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()

    return uniform_size_frames(read_video(), max_long_side=max_long_side)
