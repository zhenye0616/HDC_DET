"""Detection pipeline: one SAM2 track followed by HDC identification.

One seed box is placed on the target; the SAM2 video predictor propagates it
through the clip on its own memory, and the HDC bank labels every propagated
mask. Motion proposals may choose the seed upstream, but this stage owns no
proposal search or multi-object tracker. The server and CLI pool its per-frame
scores with the locked video rule. Point Match only visualizes the exact mask
sent to HDC; it does not participate in the decision.
This is scripts/vp_probe.py promoted into an importable, testable function.

Per-frame record (the only shape the server/CLI serialize):
    {index, track_id, track_alive, bbox|None, area, quality, score, verdict,
     pose, polygon, match_polygon, match_source}
bbox and polygon are frame-space; score/verdict/pose come from bank.query.
"""
import os
import shutil
import tempfile

import cv2
import numpy as np

from hdc_det.evalcore import MIN_AREA, MAX_FRAC
from hdc_det.mask_geometry import mask_bbox, mask_polygon
from hdc_det.mask_quality import analyze_mask
from hdc_det.refine import refine_silhouette, refined_verdict

DEFAULT_HF_MODEL = os.environ.get("HDC_SAM2_HF_MODEL",
                                  "facebook/sam2.1-hiera-tiny")


def build_video_predictor(device, hf_model=DEFAULT_HF_MODEL):
    """Load a SAM2 video predictor on `device` (the runtime segmenter)."""
    from sam2.sam2_video_predictor import SAM2VideoPredictor
    return SAM2VideoPredictor.from_pretrained(hf_model, device=device)


def _logits_to_mask(logits):
    """First-object logits -> boolean HxW mask (torch tensor or ndarray)."""
    obj = logits[0]
    arr = obj.cpu().numpy() if hasattr(obj, "cpu") else np.asarray(obj)
    return np.squeeze(arr) > 0


def _stage_frames(frames):
    """Write RGB frames as JPEGs for SAM2VideoPredictor.init_state; return dir."""
    d = tempfile.mkdtemp(prefix="hdc_vp_")
    for row, (_, rgb) in enumerate(frames):
        cv2.imwrite(os.path.join(d, f"{row:05d}.jpg"),
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
    return d


def segment_and_match(frames, seed_box, bank, predictor, *, seed_frame=0,
                      on_frame=None, generate_lock=None):
    """Seed the predictor once, propagate, query the bank per frame.

    frames: list of (source_index, rgb_uint8_HxWx3).
    seed_box: [x1, y1, x2, y2] on the sampled frame at row `seed_frame`.
    bank: HDC Bank exposing query(mask) -> (score, verdict, pose).
    predictor: object with init_state / add_new_points_or_box /
        propagate_in_video (a SAM2VideoPredictor, or a fake in tests).
    on_frame(record, rgb): optional callback per propagated frame.

    Returns the list of per-frame records. A frame with no mask (or a blown
    mask over the MAX_FRAC ceiling) yields a record with bbox=None and no
    verdict fields, so "no detection" frames are still represented.
    """
    if not frames:
        raise ValueError("no frames to process")
    h, w = frames[0][1].shape[:2]
    frame_area = float(h * w)
    ceiling = MAX_FRAC * frame_area

    def run():
        jpeg_dir = _stage_frames(frames)
        records = []
        state = None
        try:
            state = predictor.init_state(video_path=jpeg_dir,
                                         offload_video_to_cpu=True)
            predictor.add_new_points_or_box(
                state, frame_idx=seed_frame, obj_id=1,
                box=np.asarray(seed_box, dtype=np.float32))
            for fidx, obj_ids, logits in predictor.propagate_in_video(state):
                mask = _logits_to_mask(logits)
                area = int(mask.sum())
                try:
                    raw_track_id = obj_ids[0]
                    if hasattr(raw_track_id, "item"):
                        raw_track_id = raw_track_id.item()
                    track_id = int(raw_track_id)
                except (IndexError, TypeError, ValueError):
                    track_id = 1
                rec = {
                    "index": int(frames[fidx][0]),
                    "track_id": track_id,
                    "track_alive": False,
                    "bbox": None,
                    "area": area,
                }
                if MIN_AREA <= area <= ceiling:
                    rec["quality"] = analyze_mask(mask)
                    rec["bbox"] = mask_bbox(mask)
                    rec["polygon"] = mask_polygon(mask)
                    rec["track_alive"] = rec["bbox"] is not None
                    # Tiny-target silhouette conditioning: below the size gate
                    # the bank scores an intensity-refined outline instead of
                    # SAM's blob. bbox/polygon stay SAM-owned either way.
                    bank_mask, refined, _ = refine_silhouette(
                        frames[fidx][1], mask)
                    match_mask = bank_mask
                    q = bank.query(bank_mask)
                    if q is None and refined:
                        q = bank.query(mask)
                        refined = False
                        match_mask = mask
                    if q is not None:
                        score, verdict, pose = q
                        if refined:
                            verdict = refined_verdict(score, verdict)
                            rec["refined"] = True
                        rec["score"] = round(float(score), 4)
                        rec["verdict"] = verdict
                        rec["pose"] = [round(float(p), 1) for p in pose]
                        # Point Match explains the exact silhouette scored by
                        # HDC. It stays separate from the SAM-owned polygon
                        # used for tracking and the on-video overlay.
                        rec["match_polygon"] = mask_polygon(match_mask)
                        rec["match_source"] = (
                            "otsu_refined" if refined else "sam_mask"
                        )
                records.append(rec)
                if on_frame is not None:
                    on_frame(rec, frames[fidx][1])
        finally:
            if state is not None and hasattr(predictor, "reset_state"):
                predictor.reset_state(state)
            shutil.rmtree(jpeg_dir, ignore_errors=True)
        return records

    if generate_lock is None:
        return run()
    with generate_lock:
        return run()
