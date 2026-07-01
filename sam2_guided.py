"""Motion-guided SAM2 adapter.

This module stays optional: importing it does not require the `sam2` package.
The dependency is loaded only when a SAM2 backend is actually built.

Set HDC_SAM2_MPS_AUTOCAST=fp16 to run MPS inference under float16 autocast
(opt-in: faster encoder, slightly different mask scores).
"""
from contextlib import nullcontext
import os

import numpy as np
import torch
from scipy import ndimage


DEFAULT_HF_MODEL = "facebook/sam2.1-hiera-tiny"

# Crop-zoom geometry: context padding around the prompt ROI (fraction of its
# long side, floored in pixels) and the minimum crop size worth zooming.
ZOOM_CONTEXT_FRAC = 0.5
ZOOM_MIN_PAD = 16
ZOOM_MIN_CROP = 8


def _xywh_to_xyxy(box, W, H):
    x, y, w, h = [int(round(v)) for v in box]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + max(0, w)), min(H, y + max(0, h))
    if x1 <= x0 or y1 <= y0:
        return None
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def _mask_candidates(masks, scores):
    masks = np.asarray(masks)
    scores = np.asarray(scores if scores is not None else [])
    if masks.ndim == 2:
        yield masks, float(scores.reshape(-1)[0]) if scores.size else 0.0, 0
        return
    if masks.ndim == 4:
        masks = masks[0]
        scores = scores[0] if scores.ndim > 1 else scores
    if masks.ndim != 3 or masks.shape[0] == 0:
        return
    flat_scores = scores.reshape(-1) if scores.size else np.zeros((masks.shape[0],))
    for idx in range(masks.shape[0]):
        score = float(flat_scores[idx]) if idx < flat_scores.size else 0.0
        yield masks[idx], score, idx


def _split_prompt_results(idxs, masks, scores):
    """Split a batched ``predict`` result back into per-ROI ``(roi, masks,
    scores)`` triples.

    ``SAM2ImagePredictor.predict`` returns ``(C, H, W)`` for a single prompt
    and ``(B, C, H, W)`` for a prompt batch; scores follow the same shape."""
    masks = np.asarray(masks)
    scores = np.asarray(scores if scores is not None else [])
    if masks.ndim == 4:
        per_row = scores.ndim == 2 and scores.shape[0] == masks.shape[0]
        for j, roi_index in enumerate(idxs):
            yield roi_index, masks[j], (scores[j] if per_row else None)
        return
    yield idxs[0], masks, scores


def _largest_component(mask):
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    keep = int(np.argmax(sizes)) + 1
    return labels == keep


def _mask_bbox(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return [x0, y0, x1 - x0, y1 - y0]


def _mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def _mask_to_scale(mask, out_h, out_w):
    """Area-downscale a boolean mask to (out_h, out_w) at >0.5 occupancy."""
    if mask.shape[0] == out_h and mask.shape[1] == out_w:
        return mask
    try:
        import cv2
        small = cv2.resize(mask.astype(np.uint8) * 255, (out_w, out_h),
                           interpolation=cv2.INTER_AREA)
    except Exception:
        from PIL import Image
        small = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255)
                           .resize((out_w, out_h), Image.BILINEAR))
    return small > 127


class MotionGuidedSAM2:
    """SAM2 image predictor wrapper that accepts motion ROIs as prompts.

    `generate_from_rois` returns mask dictionaries so the existing
    HDC/tracker path can consume SAM2 masks without schema changes.
    """

    def __init__(self, predictor, device="cpu", multimask_output=True,
                 center_point=True, negative_points=True, prompt_variants=True,
                 min_area=4, dedupe_iou=0.92, upscaler=None):
        self.predictor = predictor
        self.device = str(device or "cpu")
        self.multimask_output = bool(multimask_output)
        self.center_point = bool(center_point)
        self.negative_points = bool(negative_points)
        self.prompt_variants = bool(prompt_variants)
        self.min_area = int(min_area)
        self.dedupe_iou = float(dedupe_iou)
        # When set, each ROI is context-cropped, upscaled, and encoded on its
        # own so SAM2's fixed-resolution encoder attends to the target.
        self.upscaler = upscaler

    def _inference_context(self):
        if self.device.startswith("cuda"):
            return torch.autocast("cuda", dtype=torch.bfloat16)
        if (self.device.startswith("mps")
                and os.environ.get("HDC_SAM2_MPS_AUTOCAST", "") == "fp16"):
            # Opt-in only: fp16 shifts predicted_iou/mask pixels slightly, so
            # it must be validated on real footage before becoming a default.
            return torch.autocast("mps", dtype=torch.float16)
        return nullcontext()

    def _prompt_batches(self, boxes):
        """Prompt variants grouped by kind, one batched ``predict`` per kind.

        Grouping by kind keeps every prompt's point count unchanged (no
        padding), so batched decoding sees the same prompts as per-ROI calls.
        Yields ``(kind, roi_indices, point_coords, point_labels)``."""
        n = len(boxes)
        batches = []
        if self.prompt_variants or not self.center_point:
            batches.append(("box", list(range(n)), None, None))
        if self.center_point:
            centers = [[(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0]
                       for b in boxes]
            coords = np.array([[c] for c in centers], dtype=np.float32)
            labels = np.ones((n, 1), dtype=np.int32)
            batches.append(("center", list(range(n)), coords, labels))
            if self.negative_points:
                idxs, neg_coords = [], []
                for i, b in enumerate(boxes):
                    x0, y0, x1, y1 = [float(v) for v in b]
                    if (x1 - x0) >= 6 and (y1 - y0) >= 6:
                        px = max(2.0, (x1 - x0) * 0.12)
                        py = max(2.0, (y1 - y0) * 0.12)
                        neg_coords.append([centers[i],
                                           [x0 + px, y0 + py],
                                           [x1 - px, y0 + py],
                                           [x0 + px, y1 - py],
                                           [x1 - px, y1 - py]])
                        idxs.append(i)
                if idxs:
                    neg_labels = np.tile(
                        np.array([1, 0, 0, 0, 0], dtype=np.int32),
                        (len(idxs), 1))
                    batches.append(("center_neg", idxs,
                                    np.asarray(neg_coords, dtype=np.float32),
                                    neg_labels))
        return batches

    def _append_candidate(self, out, localized, bbox, area, pred_score,
                          prompt_kind, candidate_index, roi, extra=None):
        payload = {
            "segmentation": localized,
            "bbox": bbox,
            "area": area,
            "predicted_iou": float(pred_score),
            "prompt_kind": prompt_kind,
            "candidate_index": int(candidate_index),
            "roi": [int(v) for v in roi],
        }
        if extra:
            payload.update(extra)
        x, y, w, h = bbox
        for existing in out:
            ex, ey, ew, eh = existing["bbox"]
            iw = min(x + w, ex + ew) - max(x, ex)
            ih = min(y + h, ey + eh) - max(y, ey)
            # Mask IoU <= bbox-intersection area / max(mask areas); skip the
            # pixel-level comparison when that bound cannot reach the
            # dedupe threshold.
            if (iw <= 0 or ih <= 0 or
                    iw * ih < self.dedupe_iou * max(area, existing["area"])):
                continue
            # Both masks are zero outside their bboxes, so IoU over the union
            # window equals full-frame IoU.
            window = (slice(min(y, ey), max(y + h, ey + eh)),
                      slice(min(x, ex), max(x + w, ex + ew)))
            if (_mask_iou(localized[window], existing["segmentation"][window])
                    >= self.dedupe_iou):
                if pred_score > existing.get("predicted_iou", 0.0):
                    # zoom-only keys must not survive from the replaced mask
                    existing.pop("segmentation_hires", None)
                    existing.pop("zoom", None)
                    existing.update(payload)
                return
        out.append(payload)

    def generate_from_rois(self, frame_rgb, rois):
        H, W = frame_rgb.shape[:2]
        boxes = [_xywh_to_xyxy(b, W, H) for b in (rois or [])]
        boxes = [b for b in boxes if b is not None]
        if not boxes:
            return []

        out = []
        with torch.inference_mode(), self._inference_context():
            if self.upscaler is None:
                self._generate_full_frame(out, frame_rgb, boxes)
            else:
                leftovers = self._generate_zoomed(out, frame_rgb, boxes)
                if leftovers:
                    self._generate_full_frame(out, frame_rgb, leftovers)
        out.sort(key=lambda r: -r.get("predicted_iou", 0.0))
        return out

    def _generate_full_frame(self, out, frame_rgb, boxes):
        H, W = frame_rgb.shape[:2]
        self.predictor.set_image(frame_rgb)
        for prompt_kind, idxs, coords, labels in self._prompt_batches(boxes):
            masks, scores, _low_res = self.predictor.predict(
                point_coords=coords,
                point_labels=labels,
                box=np.stack([boxes[i] for i in idxs]),
                multimask_output=self.multimask_output,
            )
            for roi_index, roi_masks, roi_scores in _split_prompt_results(
                    idxs, masks, scores):
                box = boxes[roi_index]
                x0, y0, x1, y1 = [int(v) for v in box]
                for mask, pred_score, candidate_index in _mask_candidates(
                        roi_masks, roi_scores):
                    # All mask pixels outside the ROI are discarded, so
                    # component analysis only needs the ROI crop.
                    sub = _largest_component(
                        np.asarray(mask[y0:y1, x0:x1]).astype(bool))
                    area = int(sub.sum())
                    if area < self.min_area:
                        continue
                    sub_bbox = _mask_bbox(sub)
                    if sub_bbox is None:
                        continue
                    bbox = [sub_bbox[0] + x0, sub_bbox[1] + y0,
                            sub_bbox[2], sub_bbox[3]]
                    localized = np.zeros((H, W), dtype=bool)
                    localized[y0:y1, x0:x1] = sub
                    self._append_candidate(
                        out, localized, bbox, area, pred_score,
                        prompt_kind, candidate_index, box)

    def _prompt_kinds(self):
        kinds = []
        if self.prompt_variants or not self.center_point:
            kinds.append("box")
        if self.center_point:
            kinds.append("center")
            if self.negative_points:
                kinds.append("center_neg")
        return kinds

    def _kind_points(self, kind, pbox):
        """Point prompts for one prompt kind on a single crop-space box."""
        if kind == "box":
            return None, None
        x0, y0, x1, y1 = [float(v) for v in pbox]
        center = [[(x0 + x1) / 2.0, (y0 + y1) / 2.0]]
        if kind == "center" or (x1 - x0) < 6 or (y1 - y0) < 6:
            # center_neg reuses the center prompt for boxes too small for
            # negatives; the duplicate result dedupes away.
            return (np.array(center, dtype=np.float32),
                    np.array([1], dtype=np.int32))
        px = max(2.0, (x1 - x0) * 0.12)
        py = max(2.0, (y1 - y0) * 0.12)
        coords = center + [[x0 + px, y0 + py],
                           [x1 - px, y0 + py],
                           [x0 + px, y1 - py],
                           [x1 - px, y1 - py]]
        return (np.array(coords, dtype=np.float32),
                np.array([1, 0, 0, 0, 0], dtype=np.int32))

    def _generate_zoomed(self, out, frame_rgb, boxes):
        """Crop-zoom path: encode each ROI's upscaled context crop.

        Returns the boxes whose crops were too degenerate to zoom; the caller
        runs those through the full-frame path."""
        H, W = frame_rgb.shape[:2]
        crops, leftovers = [], []
        for box in boxes:
            x0, y0, x1, y1 = [float(v) for v in box]
            pad = max(ZOOM_MIN_PAD, ZOOM_CONTEXT_FRAC * max(x1 - x0, y1 - y0))
            cx0 = max(0, int(np.floor(x0 - pad)))
            cy0 = max(0, int(np.floor(y0 - pad)))
            cx1 = min(W, int(np.ceil(x1 + pad)))
            cy1 = min(H, int(np.ceil(y1 + pad)))
            if cx1 - cx0 < ZOOM_MIN_CROP or cy1 - cy0 < ZOOM_MIN_CROP:
                leftovers.append(box)
                continue
            crop = frame_rgb[cy0:cy1, cx0:cx1]
            up = self.upscaler.upscale(crop)
            sy = up.shape[0] / crop.shape[0]
            sx = up.shape[1] / crop.shape[1]
            pbox = np.array([(x0 - cx0) * sx, (y0 - cy0) * sy,
                             (x1 - cx0) * sx, (y1 - cy0) * sy],
                            dtype=np.float32)
            crops.append({"box": box, "crop": (cx0, cy0, cx1, cy1),
                          "image": up, "sx": sx, "sy": sy, "pbox": pbox})
        if not crops:
            return leftovers

        kinds = self._prompt_kinds()
        if (hasattr(self.predictor, "set_image_batch")
                and hasattr(self.predictor, "predict_batch")):
            self.predictor.set_image_batch([c["image"] for c in crops])
            for kind in kinds:
                prompts = [self._kind_points(kind, c["pbox"]) for c in crops]
                has_points = any(p[0] is not None for p in prompts)
                masks_list, ious_list, _ = self.predictor.predict_batch(
                    point_coords_batch=(
                        [p[0] for p in prompts] if has_points else None),
                    point_labels_batch=(
                        [p[1] for p in prompts] if has_points else None),
                    box_batch=[c["pbox"] for c in crops],
                    multimask_output=self.multimask_output,
                )
                for c, masks, scores in zip(crops, masks_list, ious_list):
                    self._collect_zoom_candidates(out, (H, W), c, kind,
                                                  masks, scores)
        else:
            for c in crops:
                self.predictor.set_image(c["image"])
                for kind in kinds:
                    coords, labels = self._kind_points(kind, c["pbox"])
                    masks, scores, _low_res = self.predictor.predict(
                        point_coords=coords,
                        point_labels=labels,
                        box=c["pbox"],
                        multimask_output=self.multimask_output,
                    )
                    self._collect_zoom_candidates(out, (H, W), c, kind,
                                                  masks, scores)
        return leftovers

    def _collect_zoom_candidates(self, out, frame_hw, c, prompt_kind,
                                 masks, scores):
        H, W = frame_hw
        ch, cw = c["image"].shape[:2]
        cx0, cy0, cx1, cy1 = c["crop"]
        px0, py0, px1, py1 = [int(v) for v in c["pbox"]]
        px0, py0 = max(0, px0), max(0, py0)
        px1, py1 = min(cw, px1), min(ch, py1)
        if px1 <= px0 or py1 <= py0:
            return
        for mask, pred_score, candidate_index in _mask_candidates(masks,
                                                                  scores):
            comp = _largest_component(
                np.asarray(mask[py0:py1, px0:px1]).astype(bool))
            if not comp.any():
                continue
            hires = np.zeros((ch, cw), dtype=bool)
            hires[py0:py1, px0:px1] = comp
            small = _mask_to_scale(hires, cy1 - cy0, cx1 - cx0)
            area = int(small.sum())
            if area < self.min_area:
                continue
            small_bbox = _mask_bbox(small)
            if small_bbox is None:
                continue
            bbox = [small_bbox[0] + cx0, small_bbox[1] + cy0,
                    small_bbox[2], small_bbox[3]]
            localized = np.zeros((H, W), dtype=bool)
            localized[cy0:cy1, cx0:cx1] = small
            self._append_candidate(
                out, localized, bbox, area, pred_score,
                prompt_kind, candidate_index, c["box"],
                extra={"segmentation_hires": hires,
                       "zoom": {"crop": [cx0, cy0, cx1, cy1],
                                "scale": [c["sx"], c["sy"]]}})


def build_motion_guided_sam2(device="cpu", checkpoint=None, model_cfg=None,
                             hf_model=None, multimask_output=True,
                             center_point=True, negative_points=True,
                             prompt_variants=True, zoom=True):
    """Build a SAM2 image-predictor adapter.

    Configure either:
      HDC_SAM2_CHECKPOINT + HDC_SAM2_MODEL_CFG for local files, or
      HDC_SAM2_HF_MODEL for Hugging Face loading.

    ``zoom`` enables the crop-zoom super-resolution path (upscaler from
    HDC_SR_BACKEND); set HDC_SAM2_ZOOM=0 to disable at runtime.
    """
    checkpoint = checkpoint or os.environ.get("HDC_SAM2_CHECKPOINT")
    model_cfg = model_cfg or os.environ.get("HDC_SAM2_MODEL_CFG")
    hf_model = hf_model or os.environ.get("HDC_SAM2_HF_MODEL", DEFAULT_HF_MODEL)

    try:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except Exception as exc:
        raise RuntimeError(
            "SAM2 backend requested, but the `sam2` package is not installed. "
            "Install facebookresearch/sam2 and set HDC_SAM2_CHECKPOINT + "
            "HDC_SAM2_MODEL_CFG, or set HDC_SAM2_HF_MODEL."
        ) from exc

    if checkpoint or model_cfg:
        if not checkpoint or not model_cfg:
            raise RuntimeError(
                "SAM2 local loading requires both HDC_SAM2_CHECKPOINT and "
                "HDC_SAM2_MODEL_CFG."
            )
        from sam2.build_sam import build_sam2
        model = build_sam2(model_cfg, checkpoint, device=device, mode="eval")
        predictor = SAM2ImagePredictor(model)
    else:
        # from_pretrained already builds the model on `device`.
        predictor = SAM2ImagePredictor.from_pretrained(hf_model, device=device)

    upscaler = None
    if zoom and os.environ.get("HDC_SAM2_ZOOM", "1") != "0":
        from roi_zoom import build_upscaler
        upscaler = build_upscaler()

    return MotionGuidedSAM2(
        predictor,
        device=device,
        multimask_output=multimask_output,
        center_point=center_point,
        negative_points=negative_points,
        prompt_variants=prompt_variants,
        upscaler=upscaler,
    )
