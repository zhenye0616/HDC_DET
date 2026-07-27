"""Dataset adapters yielding LabeledFrame for the validation gate.

synthetic_frames consumes the existing SCENES roster; real_frames reads an
image dir + labels.json. parse_labels is pure (no image IO) so it is
unit-testable. No top-level torch/SAM import.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class LabeledFrame:
    image: np.ndarray            # (H, W, 3) uint8 RGB
    regions: list                # [{bbox:(x,y,w,h), label, airframe?, pose?}]
    sam: dict                    # {pred_iou, stability}
    source: str


def parse_labels(entries, default_sam):
    """Validate + normalize labels.json entries. Returns
    [(file, regions, sam)]. Raises ValueError on a bad label/bbox."""
    out = []
    for e in entries:
        regions = []
        for r in e["regions"]:
            if r["label"] not in ("target", "distractor"):
                raise ValueError(
                    f"{e['file']}: bad label {r['label']!r}")
            bbox = r["bbox"]
            if (len(bbox) != 4
                    or not all(isinstance(v, (int, float))
                               and not isinstance(v, bool) for v in bbox)):
                raise ValueError(
                    f"{e['file']}: bbox must be 4 numbers [x,y,w,h], got {bbox}")
            x, y, w, h = (int(v) for v in bbox)
            if w <= 0 or h <= 0:
                raise ValueError(
                    f"{e['file']}: bbox w/h must be positive, got {bbox}")
            reg = {"bbox": (x, y, w, h), "label": r["label"]}
            if "airframe" in r:
                reg["airframe"] = r["airframe"]
            if "pose" in r:
                reg["pose"] = tuple(r["pose"])
            regions.append(reg)
        out.append((e["file"], regions, e.get("sam", default_sam)))
    return out


def synthetic_frames(seed=11):
    """Build each SCENES entry into a LabeledFrame (targets + bird distractors).
    Requires renders/ (manifest + view PNGs)."""
    from hdc_det.make_demo_scenes import SCENES, load_manifest, build_scene

    manifest = load_manifest()
    frames = []
    for spec in SCENES:
        rng = np.random.default_rng(seed + sum(spec["name"].encode()) % 1000)
        img, drone_bboxes, bird_bboxes = build_scene(spec, manifest, rng)
        regions = []
        for db, d in zip(drone_bboxes, spec["drones"]):
            regions.append({"bbox": tuple(int(v) for v in db),
                            "label": "target", "airframe": "shahed-136",
                            "pose": tuple(d["pose"])})
        for bb in bird_bboxes:
            regions.append({"bbox": tuple(int(v) for v in bb),
                            "label": "distractor"})
        sl = spec["sliders"]
        frames.append(LabeledFrame(
            np.asarray(img.convert("RGB")), regions,
            {"pred_iou": sl["pred_iou"], "stability": sl["stability"]},
            spec["name"]))
    return frames


def real_frames(image_dir, labels_path, default_sam):
    """Read images + labels.json into LabeledFrames."""
    import json
    import os
    from PIL import Image

    with open(labels_path) as f:
        entries = json.load(f)
    frames = []
    for fname, regions, sam in parse_labels(entries, default_sam):
        img = Image.open(os.path.join(image_dir, fname)).convert("RGB")
        frames.append(LabeledFrame(np.asarray(img), regions, sam, fname))
    return frames
