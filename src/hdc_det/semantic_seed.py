"""Semantic seed proposals for large, slow ground targets.

The production runtime deliberately keeps this dependency lazy. Drone jobs
and manually seeded jobs do not need ``transformers`` or the OWLv2 weights.
Tank auto-seeding loads the pinned checkpoint for one acquisition, then frees
it before SAM2 propagation so both large models do not remain on MPS together.
"""

from __future__ import annotations

import gc
import os
import threading
from typing import Any, Sequence


OWLV2_MODEL_ID = os.environ.get(
    "HDC_DET_OWLV2_MODEL", "google/owlv2-base-patch16-ensemble"
)
OWLV2_MODEL_REVISION = os.environ.get(
    "HDC_DET_OWLV2_REVISION",
    "cfd3195ba4ea9592eec887ded089f4c08eff231d",
)
TANK_QUERIES = (
    "tank",
    "main battle tank",
    "armored vehicle",
    "tracked military vehicle",
    "military vehicle",
)
TANK_SCORE_THRESHOLD = float(
    os.environ.get("HDC_DET_TANK_SEED_THRESHOLD", "0.50")
)


class TankSeederUnavailable(RuntimeError):
    """OWLv2 code or its pinned checkpoint is unavailable."""


_MODEL_LOCK = threading.Lock()


def _truthy_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {
        "1", "true", "yes", "on"
    }


def _load_model(device: str) -> tuple[Any, Any]:
    """Load the pinned processor/model pair, downloading only when allowed."""
    try:
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
    except (ImportError, ModuleNotFoundError) as exc:
        raise TankSeederUnavailable(
            "tank auto-seeding requires 'transformers'; install the runtime "
            "dependencies or supply a manual seed box"
        ) from exc

    local_only = _truthy_env("HDC_DET_OWLV2_LOCAL_ONLY") or _truthy_env(
        "HF_HUB_OFFLINE"
    )
    load_args = {
        "revision": OWLV2_MODEL_REVISION,
        "local_files_only": local_only,
    }
    try:
        processor = Owlv2Processor.from_pretrained(OWLV2_MODEL_ID, **load_args)
        model = Owlv2ForObjectDetection.from_pretrained(
            OWLV2_MODEL_ID, **load_args
        ).to(device)
        model.eval()
    except Exception as exc:
        source = "local cache" if local_only else "Hugging Face/cache"
        raise TankSeederUnavailable(
            "tank auto-seeding could not load pinned OWLv2 checkpoint "
            f"{OWLV2_MODEL_ID!r}@{OWLV2_MODEL_REVISION} from {source}; "
            "pre-cache it or supply a manual seed box"
        ) from exc
    return processor, model


def _box_iou(left: Sequence[float], right: Sequence[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(
        0.0, right[3] - right[1]
    )
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def _clamp_box(box: Sequence[float], width: int, height: int):
    x1 = min(float(width), max(0.0, float(box[0])))
    y1 = min(float(height), max(0.0, float(box[1])))
    x2 = min(float(width), max(0.0, float(box[2])))
    y2 = min(float(height), max(0.0, float(box[3])))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _nms(candidates: Sequence[dict[str, Any]], iou_threshold: float = 0.85):
    kept = []
    for candidate in candidates:
        if all(
            _box_iou(candidate["box"], prior["box"]) < iou_threshold
            for prior in kept
        ):
            kept.append(candidate)
    return kept


def _release_model(model: Any, device: str, torch: Any) -> None:
    try:
        model.to("cpu")
    except Exception:
        pass
    del model
    gc.collect()
    if str(device) == "mps" and hasattr(torch, "mps"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass
    elif str(device).startswith("cuda") and hasattr(torch, "cuda"):
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def propose_tank_seed(
    frames: Sequence[tuple[int, Any]],
    *,
    device: str,
    threshold: float = TANK_SCORE_THRESHOLD,
) -> list[dict[str, Any]]:
    """Return confidence-gated, deduplicated OWLv2 boxes on frame zero.

    The 0.50 default is the frozen provisional gate from the tank seeding
    experiment. Returning an empty list is an intentional abstention, not a
    detector failure. The server uses only rank one today; returning up to
    three unique boxes preserves provenance and a safe future extension.
    """
    if not frames:
        return []
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("tank seed threshold must be between 0 and 1")

    try:
        import torch
    except (ImportError, ModuleNotFoundError) as exc:
        raise TankSeederUnavailable(
            "tank auto-seeding requires PyTorch; supply a manual seed box"
        ) from exc

    with _MODEL_LOCK:
        processor, model = _load_model(device)
        try:
            _source_index, image = frames[0]
            # Decoded/resized frames can be read-only NumPy views. Transformers
            # converts them to tensors, so provide an owned writable buffer.
            image = image.copy()
            height, width = image.shape[:2]
            text = [list(TANK_QUERIES)]
            inputs = processor(text=text, images=image, return_tensors="pt")
            inputs = {name: value.to(device) for name, value in inputs.items()}
            with torch.inference_mode():
                outputs = model(**inputs)
            target_sizes = torch.tensor([[height, width]], device=device)
            result = processor.post_process_grounded_object_detection(
                outputs,
                threshold=float(threshold),
                target_sizes=target_sizes,
                text_labels=text,
            )[0]

            boxes = result["boxes"].detach().cpu().tolist()
            scores = result["scores"].detach().cpu().tolist()
            labels = result.get("text_labels", result.get("labels", []))
            if hasattr(labels, "detach"):
                labels = labels.detach().cpu().tolist()
            candidates = []
            for box, score, label in zip(boxes, scores, labels):
                clamped = _clamp_box(box, width, height)
                if clamped is None:
                    continue
                candidates.append(
                    {
                        "row": 0,
                        "box": clamped,
                        "confidence": float(score),
                        "label": str(label),
                        "model": OWLV2_MODEL_ID,
                        "revision": OWLV2_MODEL_REVISION,
                        "threshold": float(threshold),
                    }
                )
            candidates.sort(
                key=lambda candidate: candidate["confidence"], reverse=True
            )
            selected = _nms(candidates)[:3]
            # Drop device tensors before the model is moved off the accelerator
            # in ``finally``.  Tank acquisition and SAM2 propagation must not
            # overlap their MPS/CUDA allocations.
            del result, target_sizes, outputs, inputs
            return selected
        finally:
            _release_model(model, device, torch)


__all__ = [
    "OWLV2_MODEL_ID",
    "OWLV2_MODEL_REVISION",
    "TANK_QUERIES",
    "TANK_SCORE_THRESHOLD",
    "TankSeederUnavailable",
    "propose_tank_seed",
]
