#!/usr/bin/env python3
"""Draw proposal boxes on their sampled frames for human eyeballing.

Also dumps the motion mask for each proposed row so a human can see what the
differencing latched onto. Uses the same sampling as propose.py.
"""
import json
import os
import sys
import cv2

sys.path.insert(0, os.path.dirname(__file__))
from propose import sample_frames, gray_blur, motion_mask, SEED_WINDOW, EXTRA_ROWS  # noqa

DEBUG = os.path.join(os.path.dirname(__file__), "debug")


def draw(video, proposals_json, tag):
    frames = sample_frames(video, SEED_WINDOW + EXTRA_ROWS)
    grays = [gray_blur(f) for f in frames]
    with open(proposals_json) as f:
        data = json.load(f)
    colors = [(0, 0, 255), (0, 200, 255), (0, 255, 0)]  # best -> worst (BGR)
    for rank, p in enumerate(data["proposals"]):
        r = p["row"]
        x1, y1, x2, y2 = p["box"]
        vis = frames[r].copy()
        # draw all proposals on the best frame too for context
        cv2.rectangle(vis, (x1, y1), (x2, y2), colors[rank % 3], 2)
        label = "rank%d r%d conf%.2f" % (rank, r, p["confidence"])
        cv2.putText(vis, label, (10, 30 + 24 * rank),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[rank % 3], 2)
        # crop zoom of the box region for close inspection
        cx1, cy1 = max(0, x1 - 40), max(0, y1 - 40)
        cx2, cy2 = min(vis.shape[1], x2 + 40), min(vis.shape[0], y2 + 40)
        crop = frames[r][cy1:cy2, cx1:cx2]
        if crop.size:
            crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(DEBUG, "%s_rank%d_crop.png" % (tag, rank)), crop)
        cv2.imwrite(os.path.join(DEBUG, "%s_rank%d_frame.png" % (tag, rank)), vis)
        mask, _ = motion_mask(grays, r)
        if mask is not None:
            cv2.imwrite(os.path.join(DEBUG, "%s_rank%d_mask.png" % (tag, rank)), mask)
    print("wrote overlays for", tag)


if __name__ == "__main__":
    here = os.path.dirname(__file__)
    root = os.path.abspath(os.path.join(here, "../../../../.."))
    jobs = [
        (root + "/footage/clips/real/shahed_136.mp4", here + "/shahed_136.json", "shahed_136"),
        (root + "/footage/clips/synthetic/gta_shahed_042-049.mp4", here + "/gta_shahed_042-049.json", "gta_042"),
        (root + "/footage/clips/synthetic/gta_shahed_106-113.mp4", here + "/gta_shahed_106-113.json", "gta_106"),
    ]
    for v, j, t in jobs:
        draw(v, j, t)
