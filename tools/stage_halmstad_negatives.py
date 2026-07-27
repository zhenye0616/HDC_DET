"""Build a review-only negative-mask queue from staged Halmstad sources.

This tool never reads a memory bank and never writes the frozen evaluation
corpus.  It selects frames from bbox geometry, temporal position, sensor
modality, and fail-closed source groups, then optionally runs cached SAM2 with
the ground-truth box as a prompt.

Example::

    uv run python tools/stage_halmstad_negatives.py \
      --source data/open_assets/staging/negatives/halmstad_cc0 \
      --out data/open_assets/staging/negatives/halmstad_cc0/derived

Generated masks remain ``pending_visual_review`` unless an explicit reviews
CSV maps ``candidate_id`` to ``visual_pass`` or ``visual_reject``.  A model
score can never promote a candidate by itself.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import textwrap
from typing import Any, Iterable
import uuid

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from hdc_det.mask_quality import analyze_mask
from hdc_det.negative_staging import (
    FrameCandidate,
    PinnedAcquisition,
    SourceSequence,
    assert_safe_staging_output,
    bbox_xywh_to_xyxy,
    candidates_from_sequence,
    halmstad_source_group,
    load_pinned_acquisition,
    load_halmstad_boxes,
    select_diverse_candidates,
    sha256_file,
)


SELECTION_METHOD = "bbox_farthest_point_v1_no_bank_score"
DEFAULT_MODEL = "facebook/sam2.1-hiera-tiny"
REVIEW_STATUSES = {
    "pending_visual_review",
    "visual_pass",
    "visual_reject",
    "segmentation_blocked",
}

MANIFEST_FIELDS = (
    "candidate_id",
    "frame_path",
    "box_preview_path",
    "mask_path",
    "frame_sha256",
    "mask_sha256",
    "source_video",
    "source_label",
    "source_video_sha256",
    "source_label_sha256",
    "source_dataset",
    "source_url",
    "source_commit",
    "source_acquisition_manifest",
    "source_acquisition_manifest_sha256",
    "frame_index",
    "frame_index_base",
    "frame_width",
    "frame_height",
    "bbox_x",
    "bbox_y",
    "bbox_width",
    "bbox_height",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "sensor",
    "source_group",
    "source_group_rule",
    "split",
    "object_class",
    "negative_kind",
    "license",
    "license_url",
    "selection_method",
    "selection_rank",
    "mask_model",
    "mask_model_score",
    "mask_prompt_containment_fraction",
    "mask_to_prompt_area_ratio",
    "mask_image_width",
    "mask_image_height",
    "mask_bbox_x",
    "mask_bbox_y",
    "mask_bbox_width",
    "mask_bbox_height",
    "mask_bbox_longest_side",
    "mask_area",
    "mask_component_count",
    "mask_largest_component_fraction",
    "mask_largest_component_boundary_pixel_count",
    "mask_largest_component_boundary_fraction",
    "mask_largest_component_boundary_complexity",
    "mask_largest_component_convex_hull_area",
    "mask_largest_component_solidity",
    "mask_fill_ratio",
    "mask_touches_border",
    "mask_resolution_bin",
    "mask_quality_qualified",
    "mask_quality_reasons",
    "review_status",
    "review_notes",
)


def _video_metadata(video_path: Path) -> tuple[int, int, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open source video: {video_path}")
    try:
        width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    finally:
        capture.release()
    if width <= 0 or height <= 0 or frame_count <= 0:
        raise RuntimeError(f"invalid video metadata for {video_path}")
    return width, height, frame_count


def discover_sequences(
    source_dir: Path,
    acquisition: PinnedAcquisition,
) -> tuple[SourceSequence, ...]:
    """Discover and validate the paired Halmstad files in ``source_dir``."""

    sequences: list[SourceSequence] = []
    video_names = sorted(
        item.relative_path for item in acquisition.files_with_role("video")
    )
    for video_name in video_names:
        video_path = source_dir / video_name
        label_path = video_path.with_name(f"{video_path.stem}_LABELS.mat")
        try:
            acquisition.file(label_path.name)
        except KeyError as exc:  # load_pinned_acquisition checks this first
            raise RuntimeError(f"unbound paired labels for {video_path.name}") from exc
        boxes = load_halmstad_boxes(label_path)
        width, height, video_frames = _video_metadata(video_path)
        if abs(video_frames - len(boxes)) > 1:
            raise RuntimeError(
                f"frame/label count mismatch for {video_path.name}: "
                f"video={video_frames}, labels={len(boxes)}"
            )
        usable_frames = min(video_frames, len(boxes))
        boxes = boxes[:usable_frames]
        source_group, source_group_rule = halmstad_source_group(video_path.name)
        sequences.append(
            SourceSequence(
                video_path=video_path,
                label_path=label_path,
                sensor="ir" if video_path.name.startswith("IR_") else "rgb",
                source_group=source_group,
                source_group_rule=source_group_rule,
                frame_width=width,
                frame_height=height,
                frame_count=usable_frames,
                boxes=boxes,
            )
        )
    if not sequences:
        raise RuntimeError(f"no paired Halmstad AIRPLANE videos found in {source_dir}")
    return tuple(sequences)


def read_frame(candidate: FrameCandidate) -> np.ndarray:
    """Read one selected frame as an RGB uint8 array."""

    capture = cv2.VideoCapture(str(candidate.video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open source video: {candidate.video_path}")
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, candidate.frame_index)
        ok, bgr = capture.read()
    finally:
        capture.release()
    if not ok or bgr is None:
        raise RuntimeError(
            f"cannot read frame {candidate.frame_index} from {candidate.video_path}"
        )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    binary = np.asarray(mask, dtype=bool)
    if not binary.any():
        return binary
    labels, count = ndimage.label(binary, structure=np.ones((3, 3), dtype=np.uint8))
    if count <= 1:
        return binary
    sizes = np.bincount(labels.ravel())[1:]
    return labels == int(np.argmax(sizes) + 1)


def load_predictor(model: str, device: str, *, offline: bool = True) -> Any:
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    return SAM2ImagePredictor.from_pretrained(model, device=device)


def segment_box(
    predictor: Any,
    image_rgb: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
) -> tuple[np.ndarray, float]:
    """Run SAM2's multimask box prompt and keep its best clean component."""

    import torch

    with torch.inference_mode():
        predictor.set_image(image_rgb)
        masks, scores, _ = predictor.predict(
            box=np.asarray(box_xyxy, dtype=np.float32),
            multimask_output=True,
        )
    best_index = int(np.argmax(np.asarray(scores)))
    return _largest_component(np.asarray(masks[best_index]) > 0.5), float(scores[best_index])


def _prompt_metrics(
    mask: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
) -> tuple[float, float]:
    area = int(np.count_nonzero(mask))
    if area == 0:
        return 0.0, 0.0
    x1, y1, x2, y2 = box_xyxy
    ix1, iy1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
    ix2 = min(mask.shape[1], int(np.ceil(x2)))
    iy2 = min(mask.shape[0], int(np.ceil(y2)))
    inside = int(np.count_nonzero(mask[iy1:iy2, ix1:ix2]))
    prompt_area = max((x2 - x1) * (y2 - y1), 1e-9)
    return float(inside / area), float(area / prompt_area)


def _draw_box(image_rgb: np.ndarray, box_xyxy: tuple[float, float, float, float]) -> Image.Image:
    image = Image.fromarray(image_rgb).copy()
    draw = ImageDraw.Draw(image)
    draw.rectangle(tuple(round(value) for value in box_xyxy), outline=(255, 50, 50), width=3)
    return image


def _crop_bounds(
    image_size: tuple[int, int],
    box_xyxy: tuple[float, float, float, float],
    *,
    margin: float = 0.45,
) -> tuple[int, int, int, int]:
    width, height = image_size
    x1, y1, x2, y2 = box_xyxy
    box_w, box_h = x2 - x1, y2 - y1
    return (
        max(0, int(np.floor(x1 - margin * box_w))),
        max(0, int(np.floor(y1 - margin * box_h))),
        min(width, int(np.ceil(x2 + margin * box_w))),
        min(height, int(np.ceil(y2 + margin * box_h))),
    )


def _load_reviews(path: Path | None) -> dict[str, tuple[str, str]]:
    if path is None or not path.exists():
        return {}
    reviews: dict[str, tuple[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"candidate_id", "review_status", "review_notes"}
        if not required.issubset(reader.fieldnames or ()):  # pragma: no branch
            raise ValueError(f"reviews CSV must contain {sorted(required)}")
        for line, row in enumerate(reader, start=2):
            candidate_id = row["candidate_id"].strip()
            status = row["review_status"].strip()
            if not candidate_id or status not in REVIEW_STATUSES:
                raise ValueError(f"invalid review row at {path}:{line}")
            if candidate_id in reviews:
                raise ValueError(f"duplicate review for {candidate_id}")
            reviews[candidate_id] = (status, row["review_notes"].strip())
    return reviews


def _contact_sheet(
    entries: Iterable[tuple[dict[str, Any], Image.Image, np.ndarray | None]],
    out_path: Path,
) -> None:
    entries = list(entries)
    row_height = 230
    image_cell = 250
    text_cell = 500
    sheet = Image.new(
        "RGB",
        (3 * image_cell + text_cell, max(1, len(entries)) * row_height),
        (24, 24, 24),
    )
    draw = ImageDraw.Draw(sheet)
    for row_index, (row, frame, mask) in enumerate(entries):
        y0 = row_index * row_height
        box = tuple(float(row[key]) for key in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"))
        crop_box = _crop_bounds(frame.size, box)
        boxed = frame.crop(crop_box)
        boxed.thumbnail((image_cell - 10, row_height - 10))
        sheet.paste(boxed, (5, y0 + 5))

        if mask is not None and mask.any():
            frame_array = np.asarray(frame).copy()
            frame_array[mask] = (
                0.45 * frame_array[mask] + 0.55 * np.asarray([30, 255, 70])
            ).astype(np.uint8)
            overlay = Image.fromarray(frame_array).crop(crop_box)
            overlay.thumbnail((image_cell - 10, row_height - 10))
            sheet.paste(overlay, (image_cell + 5, y0 + 5))

            mask_crop = mask[crop_box[1] : crop_box[3], crop_box[0] : crop_box[2]]
            silhouette = Image.fromarray(mask_crop.astype(np.uint8) * 255).convert("RGB")
            silhouette.thumbnail((image_cell - 10, row_height - 10))
            sheet.paste(silhouette, (2 * image_cell + 5, y0 + 5))

        group_text = "\n".join(textwrap.wrap(str(row["source_group"]), width=54))
        notes_text = "\n".join(textwrap.wrap(str(row["review_notes"]), width=72))
        text = (
            f"{row['candidate_id']}\n"
            f"{row['sensor']}  frame {row['frame_index']}  "
            f"box {float(row['bbox_width']):.0f}x{float(row['bbox_height']):.0f}\n"
            f"group: {group_text}\n"
            f"SAM {row['mask_model_score'] or 'n/a'}  "
            f"contain {row['mask_prompt_containment_fraction'] or 'n/a'}\n"
            f"quality {row['mask_quality_qualified'] or 'n/a'}  "
            f"{row['mask_resolution_bin'] or ''}\n"
            f"boundary {row['mask_largest_component_boundary_pixel_count'] or 'n/a'}  "
            f"complexity {row['mask_largest_component_boundary_complexity'] or 'n/a'}  "
            f"solidity {row['mask_largest_component_solidity'] or 'n/a'}\n"
            f"REVIEW: {row['review_status']}\n"
            f"{notes_text}"
        )
        draw.multiline_text((3 * image_cell + 8, y0 + 8), text, fill=(240, 240, 240), spacing=3)
        draw.line((0, y0 + row_height - 1, sheet.width, y0 + row_height - 1), fill=(80, 80, 80))
    sheet.save(out_path)


def _quality_fields(mask: np.ndarray | None) -> dict[str, Any]:
    if mask is None:
        return {
            "mask_image_width": "",
            "mask_image_height": "",
            "mask_bbox_x": "",
            "mask_bbox_y": "",
            "mask_bbox_width": "",
            "mask_bbox_height": "",
            "mask_bbox_longest_side": "",
            "mask_area": "",
            "mask_component_count": "",
            "mask_largest_component_fraction": "",
            "mask_largest_component_boundary_pixel_count": "",
            "mask_largest_component_boundary_fraction": "",
            "mask_largest_component_boundary_complexity": "",
            "mask_largest_component_convex_hull_area": "",
            "mask_largest_component_solidity": "",
            "mask_fill_ratio": "",
            "mask_touches_border": "",
            "mask_resolution_bin": "",
            "mask_quality_qualified": "",
            "mask_quality_reasons": "",
        }
    quality = analyze_mask(mask)
    return {
        "mask_image_width": quality["image_width"],
        "mask_image_height": quality["image_height"],
        "mask_bbox_x": "" if quality["bbox_x"] is None else quality["bbox_x"],
        "mask_bbox_y": "" if quality["bbox_y"] is None else quality["bbox_y"],
        "mask_bbox_width": quality["bbox_width"],
        "mask_bbox_height": quality["bbox_height"],
        "mask_bbox_longest_side": quality["bbox_longest_side"],
        "mask_area": quality["area"],
        "mask_component_count": quality["component_count"],
        "mask_largest_component_fraction": f"{quality['largest_component_fraction']:.6f}",
        "mask_largest_component_boundary_pixel_count": quality[
            "largest_component_boundary_pixel_count"
        ],
        "mask_largest_component_boundary_fraction": (
            f"{quality['largest_component_boundary_fraction']:.6f}"
        ),
        "mask_largest_component_boundary_complexity": (
            f"{quality['largest_component_boundary_complexity']:.6f}"
        ),
        "mask_largest_component_convex_hull_area": quality[
            "largest_component_convex_hull_area"
        ],
        "mask_largest_component_solidity": (
            f"{quality['largest_component_solidity']:.6f}"
        ),
        "mask_fill_ratio": f"{quality['fill_ratio']:.6f}",
        "mask_touches_border": str(bool(quality["touches_border"])).lower(),
        "mask_resolution_bin": quality["resolution_bin"],
        "mask_quality_qualified": str(bool(quality["qualified"])).lower(),
        "mask_quality_reasons": json.dumps(quality["qualification_reasons"], separators=(",", ":")),
    }


def _build_stage_tree(
    args: argparse.Namespace,
    *,
    source_dir: Path,
    out_dir: Path,
    acquisition: PinnedAcquisition,
    reviews: dict[str, tuple[str, str]],
) -> tuple[list[dict[str, Any]], str | None]:
    """Build a complete derived tree at a new, unpublished location."""

    manifest_path = out_dir / "manifest.csv"
    frame_dir = out_dir / "frames"
    box_dir = out_dir / "boxes"
    mask_dir = out_dir / "masks"
    for directory in (out_dir, frame_dir, box_dir, mask_dir):
        directory.mkdir(parents=True, exist_ok=True)

    sequences = discover_sequences(source_dir, acquisition)
    candidates = [
        candidate
        for sequence in sequences
        for candidate in candidates_from_sequence(sequence)
    ]
    selected = select_diverse_candidates(
        candidates,
        max_per_source_group=args.max_per_source_group,
        max_per_video=args.max_per_video,
        min_longest_side=args.min_longest_side,
    )
    if not selected:
        raise RuntimeError("selection produced no candidates")

    predictor = None
    segmentation_blocker: str | None = None
    if args.segment != "off":
        try:
            predictor = load_predictor(args.model, args.device, offline=not args.allow_network)
        except Exception as exc:
            segmentation_blocker = f"{type(exc).__name__}: {exc}"
            if args.segment == "required":
                raise
            print(f"WARNING: SAM2 unavailable; staging frames+boxes only: {segmentation_blocker}", file=sys.stderr)

    source_hashes: dict[Path, str] = {}
    rows: list[dict[str, Any]] = []
    contact_entries: list[tuple[dict[str, Any], Image.Image, np.ndarray | None]] = []

    for rank, candidate in enumerate(selected, start=1):
        image_rgb = read_frame(candidate)
        if image_rgb.shape[:2] != (candidate.frame_height, candidate.frame_width):
            raise RuntimeError(f"decoded frame dimensions changed for {candidate.stable_id}")
        box_xyxy = bbox_xywh_to_xyxy(
            candidate.bbox_xywh,
            image_width=candidate.frame_width,
            image_height=candidate.frame_height,
        )
        frame_path = frame_dir / f"{candidate.stable_id}.png"
        box_path = box_dir / f"{candidate.stable_id}.png"
        Image.fromarray(image_rgb).save(frame_path)
        boxed_frame = _draw_box(image_rgb, box_xyxy)
        boxed_frame.save(box_path)

        mask: np.ndarray | None = None
        mask_score: float | None = None
        mask_path: Path | None = None
        containment: float | None = None
        area_ratio: float | None = None
        if predictor is not None:
            mask, mask_score = segment_box(predictor, image_rgb, box_xyxy)
            mask_path = mask_dir / f"{candidate.stable_id}.png"
            Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
            containment, area_ratio = _prompt_metrics(mask, box_xyxy)

        default_status = (
            "pending_visual_review" if mask is not None else "segmentation_blocked"
        )
        review_status, review_notes = reviews.get(
            candidate.stable_id,
            (default_status, segmentation_blocker or ""),
        )
        if review_status == "visual_pass" and mask is None:
            raise ValueError(f"cannot visually pass {candidate.stable_id} without a mask")

        if candidate.video_path not in source_hashes:
            source_hashes[candidate.video_path] = sha256_file(candidate.video_path)
        if candidate.label_path not in source_hashes:
            source_hashes[candidate.label_path] = sha256_file(candidate.label_path)
        video_hash = source_hashes[candidate.video_path]
        label_hash = source_hashes[candidate.label_path]
        x, y, width, height = candidate.bbox_xywh
        x1, y1, x2, y2 = box_xyxy
        row: dict[str, Any] = {
            "candidate_id": candidate.stable_id,
            "frame_path": str(frame_path.relative_to(out_dir)),
            "box_preview_path": str(box_path.relative_to(out_dir)),
            "mask_path": "" if mask_path is None else str(mask_path.relative_to(out_dir)),
            "frame_sha256": sha256_file(frame_path),
            "mask_sha256": "" if mask_path is None else sha256_file(mask_path),
            "source_video": str(candidate.video_path.relative_to(source_dir)),
            "source_label": str(candidate.label_path.relative_to(source_dir)),
            "source_video_sha256": video_hash,
            "source_label_sha256": label_hash,
            "source_dataset": acquisition.dataset,
            "source_url": acquisition.source_url,
            "source_commit": acquisition.source_commit,
            "source_acquisition_manifest": acquisition.manifest_path.name,
            "source_acquisition_manifest_sha256": acquisition.manifest_sha256,
            "frame_index": candidate.frame_index,
            "frame_index_base": 0,
            "frame_width": candidate.frame_width,
            "frame_height": candidate.frame_height,
            "bbox_x": f"{x:.6f}",
            "bbox_y": f"{y:.6f}",
            "bbox_width": f"{width:.6f}",
            "bbox_height": f"{height:.6f}",
            "bbox_x1": f"{x1:.6f}",
            "bbox_y1": f"{y1:.6f}",
            "bbox_x2": f"{x2:.6f}",
            "bbox_y2": f"{y2:.6f}",
            "sensor": candidate.sensor,
            "source_group": candidate.source_group,
            "source_group_rule": candidate.source_group_rule,
            "split": "staging",
            "object_class": "airplane",
            "negative_kind": "object_confuser",
            "license": acquisition.license_id,
            "license_url": acquisition.license_url,
            "selection_method": SELECTION_METHOD,
            "selection_rank": rank,
            "mask_model": "" if mask is None else args.model,
            "mask_model_score": "" if mask_score is None else f"{mask_score:.6f}",
            "mask_prompt_containment_fraction": "" if containment is None else f"{containment:.6f}",
            "mask_to_prompt_area_ratio": "" if area_ratio is None else f"{area_ratio:.6f}",
            "review_status": review_status,
            "review_notes": review_notes,
        }
        row.update(_quality_fields(mask))
        missing = set(MANIFEST_FIELDS) - row.keys()
        if missing:
            raise AssertionError(f"manifest row missing fields: {sorted(missing)}")
        rows.append(row)
        contact_entries.append((row, boxed_frame, mask))

    unknown_reviews = set(reviews) - {row["candidate_id"] for row in rows}
    if unknown_reviews:
        raise ValueError(f"reviews reference unselected candidates: {sorted(unknown_reviews)}")

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    _contact_sheet(contact_entries, out_dir / "contact_sheet.png")
    return rows, segmentation_blocker


def _publish_stage_tree(
    staged_dir: Path,
    out_dir: Path,
    *,
    overwrite: bool,
) -> None:
    """Publish a completed tree while retaining the old tree until commit."""

    # Recheck at commit time in case a freeze marker appeared during a long
    # segmentation run.
    assert_safe_staging_output(out_dir)
    if not out_dir.exists():
        os.replace(staged_dir, out_dir)
        return
    if not overwrite:
        raise RuntimeError(f"{out_dir} exists; pass --overwrite to regenerate")

    backup = out_dir.with_name(f".{out_dir.name}.backup-{uuid.uuid4().hex}")
    os.replace(out_dir, backup)
    try:
        os.replace(staged_dir, out_dir)
    except BaseException:
        os.replace(backup, out_dir)
        raise
    shutil.rmtree(backup)


def stage(args: argparse.Namespace) -> tuple[list[dict[str, Any]], str | None]:
    source_dir = args.source.resolve()
    out_dir = assert_safe_staging_output(args.out)
    if source_dir == out_dir or out_dir in source_dir.parents:
        raise RuntimeError("staging output cannot contain or replace the source snapshot")

    existing_nonempty = out_dir.is_dir() and next(out_dir.iterdir(), None) is not None
    if existing_nonempty and not args.overwrite:
        raise RuntimeError(f"{out_dir} exists; pass --overwrite to regenerate")

    # Hash the complete acquisition before creating or changing output files.
    acquisition = load_pinned_acquisition(source_dir)

    reviews_path = args.reviews
    if reviews_path is None and (out_dir / "reviews.csv").exists():
        reviews_path = out_dir / "reviews.csv"
    reviews = _load_reviews(reviews_path)

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staged_dir = Path(
        tempfile.mkdtemp(prefix=f".{out_dir.name}.build-", dir=out_dir.parent)
    )
    try:
        rows, blocker = _build_stage_tree(
            args,
            source_dir=source_dir,
            out_dir=staged_dir,
            acquisition=acquisition,
            reviews=reviews,
        )

        # Keep the two human-maintained queue files across an atomic rebuild.
        old_readme = out_dir / "README.md"
        if old_readme.is_file():
            shutil.copy2(old_readme, staged_dir / "README.md")
        if reviews_path is not None and reviews_path.is_file():
            shutil.copy2(reviews_path, staged_dir / "reviews.csv")

        _publish_stage_tree(staged_dir, out_dir, overwrite=args.overwrite)
    except BaseException:
        if staged_dir.exists():
            shutil.rmtree(staged_dir)
        raise
    return rows, blocker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-per-source-group", type=int, default=8)
    parser.add_argument("--max-per-video", type=int, default=1)
    parser.add_argument("--min-longest-side", type=float, default=16.0)
    parser.add_argument("--segment", choices=("auto", "required", "off"), default="auto")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--allow-network",
        action="store_true",
        help="allow Hugging Face network access (default is cache-only)",
    )
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows, blocker = stage(args)
    print(f"staged {len(rows)} negative candidates in {args.out}")
    print(f"manifest: {args.out / 'manifest.csv'}")
    print(f"contact sheet: {args.out / 'contact_sheet.png'}")
    if blocker:
        print(f"segmentation blocker: {blocker}")
    elif args.segment != "off":
        statuses: dict[str, int] = {}
        for row in rows:
            status = str(row["review_status"])
            statuses[status] = statuses.get(status, 0) + 1
        summary = ", ".join(
            f"{status}={count}" for status, count in sorted(statuses.items())
        )
        print(f"review statuses: {summary}")


if __name__ == "__main__":
    main()
