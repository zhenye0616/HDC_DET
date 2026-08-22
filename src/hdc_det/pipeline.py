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
     pose, memory_index?, polygon, match_polygon, match_source, part_points?}
bbox and polygon are frame-space; score/verdict/pose and optional
memory_index come from the bank query. ``part_points`` is additive,
display-only explanation metadata and is never read back into a decision.
"""
import os
import shutil
import tempfile

import cv2
import numpy as np

from hdc_det.evalcore import MIN_AREA, MAX_FRAC
from hdc_det.mask_geometry import mask_bbox, mask_polygon
from hdc_det.mask_quality import analyze_mask
from hdc_det.partpoints import (
    place_explanation_safe,
    select_display_pose,
    withheld_explanation,
)
from hdc_det.refine import refine_silhouette, refined_verdict

DEFAULT_HF_MODEL = os.environ.get("HDC_SAM2_HF_MODEL",
                                  "facebook/sam2.1-hiera-tiny")
DEFAULT_SAM2_IMAGE_SIZE = 1024
DEFAULT_SAM2_MASK_MEMORY = 3
SAM2_MEMORY_PE_POLICY = "tail"
SAM2_MASK_MEMORY_ENV = "HDC_SAM2_MASK_MEMORY"


def resolve_mask_memory(mask_memory=None):
    """Resolve and validate the requested SAM2 rolling-memory depth.

    ``None`` reads ``HDC_SAM2_MASK_MEMORY`` at call time, which keeps the
    default visible to the server while still allowing an explicit rollback
    to the checkpoint-native seven slots.  The checkpoint's upper bound is
    validated after it is loaded by :func:`configure_video_predictor_memory`.
    """
    raw = (os.environ.get(SAM2_MASK_MEMORY_ENV,
                          str(DEFAULT_SAM2_MASK_MEMORY))
           if mask_memory is None else mask_memory)
    if isinstance(raw, bool):
        raise ValueError("SAM2 mask memory must be a positive integer")
    if isinstance(raw, int):
        count = raw
    elif isinstance(raw, str):
        try:
            count = int(raw.strip())
        except ValueError as exc:
            raise ValueError(
                f"{SAM2_MASK_MEMORY_ENV} must be a positive integer, got "
                f"{raw!r}"
            ) from exc
    else:
        raise ValueError("SAM2 mask memory must be a positive integer")
    if count < 1:
        raise ValueError("SAM2 mask memory must be at least 1")
    return count


def video_predictor_config(mask_memory=None, hf_model=DEFAULT_HF_MODEL):
    """Return the authoritative runtime SAM2 configuration for reporting."""
    return {
        "model": hf_model,
        "image_size": DEFAULT_SAM2_IMAGE_SIZE,
        "mask_memory": resolve_mask_memory(mask_memory),
        "memory_pe_policy": SAM2_MEMORY_PE_POLICY,
    }


def configure_video_predictor_memory(predictor, mask_memory=None):
    """Apply the validated tail positional-embedding memory policy.

    SAM2.1 tiny is pretrained with seven temporal slots.  The controlled
    cross-video benchmark selected the last three positional embeddings
    (source indices ``[4, 5, 6]``) when running with three slots.  This helper
    intentionally runs *after* ``from_pretrained`` so the selected values are
    copied from the loaded checkpoint rather than initialized afresh.

    Returns the checkpoint positional-embedding indices retained by the
    configured predictor.
    """
    count = resolve_mask_memory(mask_memory)
    try:
        native_count = int(predictor.num_maskmem)
        positional_embeddings = predictor.maskmem_tpos_enc
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            "SAM2 predictor does not expose a valid mask-memory layout"
        ) from exc
    if native_count < 1:
        raise ValueError("SAM2 checkpoint has no mask-memory slots")
    if count > native_count:
        raise ValueError(
            f"SAM2 mask memory {count} exceeds checkpoint capacity "
            f"{native_count}"
        )
    if len(positional_embeddings) != native_count:
        raise ValueError(
            "SAM2 checkpoint mask-memory count does not match its temporal "
            "positional embeddings"
        )

    source_indices = list(range(native_count - count, native_count))
    if count == native_count:
        return source_indices

    # Import lazily so the dependency-free pipeline control-flow tests can
    # continue to use a fake predictor without importing the model runtime.
    import torch

    index = torch.as_tensor(source_indices,
                            device=positional_embeddings.device)
    selected = torch.index_select(positional_embeddings, 0, index)
    predictor.maskmem_tpos_enc = torch.nn.Parameter(
        selected.detach().clone(),
        requires_grad=bool(positional_embeddings.requires_grad),
    )
    predictor.num_maskmem = count
    return source_indices


def build_video_predictor(device, hf_model=DEFAULT_HF_MODEL, *,
                          mask_memory=None):
    """Load and configure the SAM2 video predictor on ``device``."""
    from sam2.sam2_video_predictor import SAM2VideoPredictor
    predictor = SAM2VideoPredictor.from_pretrained(hf_model, device=device)
    configure_video_predictor_memory(predictor, mask_memory)
    return predictor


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
                      on_frame=None, generate_lock=None, part_annotation=None):
    """Seed the predictor once, propagate both ways, query the bank per frame.

    frames: list of (source_index, rgb_uint8_HxWx3).
    seed_box: [x1, y1, x2, y2] on the sampled frame at row `seed_frame`.
    bank: HDC Bank exposing query(mask) -> (score, verdict, pose), optionally
        query_with_index(mask) -> (score, verdict, pose, memory_index).
    predictor: object with init_state / add_new_points_or_box /
        propagate_in_video (a SAM2VideoPredictor, or a fake in tests).
    on_frame(record, rgb): optional callback per propagated frame.
    part_annotation: optional baked part-point sidecar (hdc_det.partpoints).
        Purely an explainer: it is read only AFTER the verdict is final, adds
        the `part_points` field, and can never change score, verdict or pose.

    A nonzero seed first propagates in reverse through row zero, then forward
    through the end of the clip.  Records and callbacks are emitted exactly
    once in chronological sampled-row order.  A frame with no mask (or a blown
    mask over the MAX_FRAC ceiling) yields a record with bbox=None and no
    verdict fields, so "no detection" frames are still represented.
    """
    if not frames:
        raise ValueError("no frames to process")
    if isinstance(seed_frame, bool):
        raise ValueError("seed_frame must be a sampled-frame row")
    try:
        seed_frame = int(seed_frame)
    except (TypeError, ValueError) as exc:
        raise ValueError("seed_frame must be a sampled-frame row") from exc
    if not 0 <= seed_frame < len(frames):
        raise ValueError(
            f"seed_frame {seed_frame} is outside 0..{len(frames) - 1}"
        )
    h, w = frames[0][1].shape[:2]
    frame_area = float(h * w)
    ceiling = MAX_FRAC * frame_area

    indexed_query = getattr(bank, "query_with_index", None)

    def query_bank(mask):
        if callable(indexed_query):
            result = indexed_query(mask)
            if result is None:
                return None
            score, verdict, pose, memory_index = result
            return score, verdict, pose, int(memory_index)
        result = bank.query(mask)
        if result is None:
            return None
        score, verdict, pose = result
        return score, verdict, pose, None

    def record_from_output(fidx, obj_ids, logits):
        if not 0 <= int(fidx) < len(frames):
            raise RuntimeError(
                f"SAM emitted out-of-range sampled row {fidx}"
            )
        fidx = int(fidx)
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
            # Tiny-target silhouette conditioning: below the size gate the
            # bank scores an intensity-refined outline instead of SAM's blob.
            # bbox/polygon stay SAM-owned either way.
            bank_mask, refined, _ = refine_silhouette(frames[fidx][1], mask)
            match_mask = bank_mask
            q = query_bank(bank_mask)
            if q is None and refined:
                q = query_bank(mask)
                refined = False
                match_mask = mask
            if q is not None:
                score, verdict, pose, memory_index = q
                if refined:
                    verdict = refined_verdict(score, verdict)
                    rec["refined"] = True
                rec["score"] = round(float(score), 4)
                rec["verdict"] = verdict
                rec["pose"] = [round(float(p), 1) for p in pose]
                if memory_index is not None:
                    rec["memory_index"] = memory_index
                # Point Match explains the exact silhouette scored by HDC. It
                # stays separate from the SAM-owned tracking/display polygon.
                rec["match_polygon"] = mask_polygon(match_mask)
                rec["match_source"] = (
                    "otsu_refined" if refined else "sam_mask"
                )
                # Display-only explainer, computed only after every identity
                # field above is fixed. A refined mask lives in upscaled crop
                # coordinates, so it must never place a frame-space point.
                if part_annotation is not None:
                    if refined:
                        explanation = withheld_explanation(
                            "refined_coordinates_unsupported", rec["pose"]
                        )
                    else:
                        try:
                            selection = select_display_pose(
                                bank,
                                match_mask,
                                pose,
                                memory_index,
                                part_annotation,
                                identity_score=float(score),
                            )
                            explanation = place_explanation_safe(
                                match_mask,
                                selection,
                                part_annotation,
                            )
                            explanation["identity_pose"] = list(rec["pose"])
                        except Exception:                 # pragma: no cover
                            # Annotation code is diagnostic only. Even a
                            # malformed bank/sidecar cannot break a frame.
                            explanation = withheld_explanation(
                                "internal_error", rec["pose"]
                            )

                    # REJECT still describes what the low-scoring comparison
                    # aligned, but it must not serialize an affirmative target
                    # feature claim. Temporal identity, if latched, is separate.
                    if verdict == "REJECT" and explanation.get("points"):
                        explanation["evidence"] = "low"
                        for point in explanation.get("points", []):
                            # A REJECT aligns a shape, not an identified tank
                            # component, so its one demo marker is explicitly
                            # non-affirmative.
                            point["name"] = "barrel_like_tip"
                            point["part"] = "SHAPE"
                            point["identified"] = False
                            point["label"] = "BARREL-LIKE TIP"
                    rec["part_points"] = explanation
        return rec

    def run():
        jpeg_dir = _stage_frames(frames)
        records = []
        emitted_rows = set()
        state = None

        def emit(fidx, record):
            if fidx in emitted_rows:
                return
            emitted_rows.add(fidx)
            records.append(record)
            if on_frame is not None:
                on_frame(record, frames[fidx][1])

        try:
            state = predictor.init_state(video_path=jpeg_dir,
                                         offload_video_to_cpu=True)
            predictor.add_new_points_or_box(
                state, frame_idx=seed_frame, obj_id=1,
                box=np.asarray(seed_box, dtype=np.float32))

            # SAM2's forward iterator starts at the conditioning frame. For a
            # later seed, run the short reverse side first, buffer it, and emit
            # rows 0..seed chronologically. The subsequent forward iterator is
            # already chronological; its duplicate seed row is ignored.
            if seed_frame > 0:
                reverse_records = {}
                for fidx, obj_ids, logits in predictor.propagate_in_video(
                    state, start_frame_idx=seed_frame, reverse=True
                ):
                    fidx = int(fidx)
                    if fidx > seed_frame:
                        raise RuntimeError(
                            f"reverse SAM pass emitted future row {fidx}"
                        )
                    if fidx not in reverse_records:
                        reverse_records[fidx] = record_from_output(
                            fidx, obj_ids, logits
                        )
                expected_reverse = set(range(seed_frame + 1))
                if set(reverse_records) != expected_reverse:
                    missing = sorted(expected_reverse - set(reverse_records))
                    raise RuntimeError(
                        f"reverse SAM pass omitted sampled rows {missing}"
                    )
                for fidx in range(seed_frame + 1):
                    emit(fidx, reverse_records[fidx])

            forward_kwargs = (
                {"start_frame_idx": seed_frame} if seed_frame > 0 else {}
            )
            next_forward_row = seed_frame + 1 if seed_frame > 0 else 0
            for fidx, obj_ids, logits in predictor.propagate_in_video(
                state, **forward_kwargs
            ):
                fidx = int(fidx)
                if fidx in emitted_rows:
                    continue
                if fidx != next_forward_row:
                    raise RuntimeError(
                        "forward SAM pass emitted sampled rows out of order: "
                        f"expected {next_forward_row}, got {fidx}"
                    )
                emit(fidx, record_from_output(fidx, obj_ids, logits))
                next_forward_row += 1

            if len(emitted_rows) != len(frames):
                missing = sorted(set(range(len(frames))) - emitted_rows)
                raise RuntimeError(f"SAM propagation omitted sampled rows {missing}")
        finally:
            if state is not None and hasattr(predictor, "reset_state"):
                predictor.reset_state(state)
            shutil.rmtree(jpeg_dir, ignore_errors=True)
        return records

    if generate_lock is None:
        return run()
    with generate_lock:
        return run()
