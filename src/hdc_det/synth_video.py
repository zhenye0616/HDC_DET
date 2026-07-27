"""Synthetic video from renders: animate silhouettes along constant-velocity
trajectories, composite onto sky, emit frames + ground-truth tracks.

New module (HLDEO's generate_scene only inspired the seeded-track idea); reuses
this repo's render/composite helpers. Trajectory/schedule helpers are pure and
torch-free; generate() needs renders/.
"""
import os

import numpy as np
from PIL import Image

from hdc_det.make_demo_scenes import (sky_clear, sky_overcast, composite_drone,
                              load_manifest)

W, H = 1280, 720


def trajectory(start, vel, n_frames):
    """Constant-velocity centers: (n_frames, 2)."""
    t = np.arange(n_frames)[:, None]
    return np.asarray(start, float)[None, :] + t * np.asarray(vel, float)[None, :]


def object_schedule(spec, n_frames):
    """Per-frame {center, width, pose} or None before spec['enter_frame']."""
    enter = spec.get("enter_frame", 0)
    # trajectory starts at spec['start'] on the entry frame (origin reset)
    centers = trajectory(spec["start"], spec["vel"], n_frames)
    out = []
    for i in range(n_frames):
        if i < enter:
            out.append(None)
        else:
            out.append({"center": tuple(centers[i - enter]),
                        "width": spec["width"], "pose": spec["pose"]})
    return out


_SCENARIOS = {
    "pan": [dict(start=(300.0, 250.0), vel=(40.0, 8.0), width=90,
                 pose=(0, -90, 30), enter_frame=0)],
    "appearance": [
        dict(start=(300.0, 250.0), vel=(35.0, 0.0), width=90,
             pose=(0, -90, 30), enter_frame=0),
        dict(start=(950.0, 200.0), vel=(-30.0, 10.0), width=70,
             pose=(90, -15, 0), enter_frame=6)],
    "crossing": [
        dict(start=(250.0, 200.0), vel=(60.0, 20.0), width=85,
             pose=(0, -90, 0), enter_frame=0),
        dict(start=(1000.0, 520.0), vel=(-60.0, -20.0), width=85,
             pose=(0, -90, 30), enter_frame=0)],
}


def generate(scenario, seed=7, n_frames=12):
    """Return (frames, gt). gt[i] = list of {id, bbox, pose} for frame i."""
    if scenario not in _SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}")
    rng = np.random.default_rng(seed)
    manifest = load_manifest()
    specs = _SCENARIOS[scenario]
    schedules = [object_schedule(s, n_frames) for s in specs]

    # One STABLE background for the whole clip, so frame-differencing in the
    # motion proposer isolates the moving drones (alternating skies would make
    # every pixel change and flood the proposer with spurious ROIs).
    bg = sky_clear(W, H, rng) if scenario != "appearance" else sky_overcast(W, H, rng)

    frames, gt = [], []
    for i in range(n_frames):
        img = Image.fromarray(bg.copy())
        per_frame = []
        for oid, sched in enumerate(schedules):
            slot = sched[i]
            if slot is None:
                continue
            fname = manifest[tuple(slot["pose"])]
            from hdc_det import paths
            render = Image.open(os.path.join(paths.RENDERS_DIR, fname))
            bbox = composite_drone(img, render, slot["center"], slot["width"])
            per_frame.append({"id": oid, "bbox": bbox, "pose": slot["pose"]})
        frames.append(np.asarray(img))
        gt.append(per_frame)
    return frames, gt
