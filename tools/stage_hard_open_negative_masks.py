"""Create a review-only SAM2 mask tranche from pinned confuser still images.

The tool accepts the source registry plus a strict CSV containing exactly one
manual target box for each selected asset. It verifies every source in the
registry before loading cached SAM2 weights, runs box-only prompts in offline
mode, and publishes a transactionally validated staging tree. It never reads
a memory bank, never writes a frozen/evaluation/bank-source path, and cannot
authorize any generated mask for bank or evaluation use.

Example::

    .venv/bin/python tools/stage_hard_open_negative_masks.py \
      --source-root data/open_assets/staging/negatives/hard_open_v2 \
      --provenance data/open_assets/staging/negatives/hard_open_v2/provenance.csv \
      --prompts data/open_assets/staging/negatives/hard_open_v2/prompts.csv \
      --out data/open_assets/staging/negatives/hard_open_v2/derived_sam2_v1 \
      --device mps
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import textwrap
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from hdc_det.hard_negative_staging import (
    BoxPrompt,
    HardNegativeSource,
    assert_review_staging_output,
    load_box_prompts,
    load_verified_sources,
    sha256_file,
)
from hdc_det.mask_quality import analyze_mask
from hdc_det.output_safety import assert_safe_output_path
from hdc_det.positive_staging import publish_directory_transactionally


SCHEMA_VERSION = 1
DEFAULT_MODEL = "facebook/sam2.1-hiera-small"
SELECTION_METHOD = "manual_single_bbox_v1_no_bank_score"
POSTPROCESS = "largest_8_connected_component_only_v1"
REVIEW_STATUS = "pending_visual_review"

MANIFEST_FIELDS = (
    "segmentation_id",
    "asset_id",
    "source_path",
    "source_sha256",
    "source_byte_size",
    "source_width",
    "source_height",
    "mime_type",
    "object_class",
    "negative_kind",
    "source_group",
    "source_title",
    "landing_url",
    "original_url",
    "license_id",
    "license_url",
    "author",
    "identity_confidence",
    "view_quality",
    "expected_hardness",
    "bbox_xyxy",
    "selection_method",
    "model_id",
    "model_revision",
    "model_checkpoint_sha256",
    "selected_mask_index",
    "sam_scores",
    "postprocess",
    "mask_path",
    "mask_sha256",
    "overlay_path",
    "overlay_sha256",
    "mask_prompt_containment_fraction",
    "mask_to_prompt_area_ratio",
    "mask_area",
    "mask_bbox_xywh",
    "mask_component_count",
    "mask_largest_component_fraction",
    "mask_boundary_complexity",
    "mask_solidity",
    "mask_touches_border",
    "mask_quality_qualified",
    "mask_quality_reasons",
    "review_status",
    "review_notes",
    "evaluation_role",
    "bank_inclusion_authorized",
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _resolve_cached_checkpoint(model_id: str) -> tuple[str, Path]:
    """Resolve one already-cached Hugging Face SAM2 checkpoint."""

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub.constants import HF_HUB_CACHE

    model_dir = Path(HF_HUB_CACHE) / ("models--" + model_id.replace("/", "--"))
    ref = model_dir / "refs" / "main"
    if not ref.is_file():
        raise RuntimeError(f"cached model ref not found: {ref}")
    revision = ref.read_text(encoding="utf-8").strip()
    if not revision:
        raise RuntimeError(f"cached model ref is empty: {ref}")
    snapshot = model_dir / "snapshots" / revision
    checkpoints = sorted(snapshot.glob("*.pt"))
    if len(checkpoints) != 1:
        raise RuntimeError(f"expected one cached .pt checkpoint in {snapshot}")
    return revision, checkpoints[0].resolve()


def _load_predictor(model_id: str, device: str) -> Any:
    """Load SAM2 with Hub network access disabled for the entire process."""

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    return SAM2ImagePredictor.from_pretrained(model_id, device=device)


def _segment_box(
    predictor: Any,
    image_rgb: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Run one box-only multimask prompt and return all candidate masks."""

    import torch

    with torch.inference_mode():
        predictor.set_image(image_rgb)
        masks, scores, _ = predictor.predict(
            box=np.asarray(bbox_xyxy, dtype=np.float32),
            multimask_output=True,
        )
    masks = np.asarray(masks) > 0.5
    scores = np.asarray(scores, dtype=np.float64)
    if masks.ndim != 3 or masks.shape[0] != 3 or scores.shape != (3,):
        raise RuntimeError("SAM2 multimask output did not contain three candidates")
    if masks.shape[1:] != image_rgb.shape[:2]:
        raise RuntimeError("SAM2 mask dimensions do not match source image")
    selected = int(np.argmax(scores))
    return masks, scores, selected


def _largest_component(mask: np.ndarray) -> np.ndarray:
    binary = np.asarray(mask, dtype=bool)
    labels, count = ndimage.label(binary, structure=np.ones((3, 3), dtype=np.uint8))
    if count <= 1:
        return binary
    sizes = np.bincount(labels.ravel())[1:]
    return labels == int(np.argmax(sizes) + 1)


def _prompt_metrics(
    mask: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
) -> tuple[float, float]:
    area = int(np.count_nonzero(mask))
    if area == 0:
        return 0.0, 0.0
    x1, y1, x2, y2 = bbox_xyxy
    ix1, iy1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
    ix2 = min(mask.shape[1], int(np.ceil(x2)))
    iy2 = min(mask.shape[0], int(np.ceil(y2)))
    inside = int(np.count_nonzero(mask[iy1:iy2, ix1:ix2]))
    prompt_area = max((x2 - x1) * (y2 - y1), 1e-9)
    return float(inside / area), float(area / prompt_area)


def _overlay(
    image: Image.Image,
    mask: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
) -> Image.Image:
    rgb = np.asarray(image.convert("RGB")).copy()
    boundary = mask & ~ndimage.binary_erosion(
        mask, structure=np.ones((3, 3), dtype=bool)
    )
    rgb[mask] = (
        0.62 * rgb[mask] + 0.38 * np.asarray([25, 235, 70], dtype=np.float64)
    ).astype(np.uint8)
    rgb[boundary] = np.asarray([255, 35, 35], dtype=np.uint8)
    result = Image.fromarray(rgb)
    draw = ImageDraw.Draw(result)
    draw.rectangle(bbox_xyxy, outline=(255, 210, 20), width=3)
    return result


def _prompt_panel(
    image: Image.Image,
    bbox_xyxy: tuple[float, float, float, float],
) -> Image.Image:
    result = image.convert("RGB").copy()
    ImageDraw.Draw(result).rectangle(bbox_xyxy, outline=(255, 210, 20), width=3)
    return result


def _review_crop(
    image_size: tuple[int, int],
    bbox_xyxy: tuple[float, float, float, float],
    mask: np.ndarray,
    *,
    margin: float = 0.2,
) -> tuple[int, int, int, int]:
    width, height = image_size
    x1, y1, x2, y2 = bbox_xyxy
    ys, xs = np.nonzero(mask)
    if len(xs):
        x1, y1 = min(x1, float(xs.min())), min(y1, float(ys.min()))
        x2, y2 = max(x2, float(xs.max() + 1)), max(y2, float(ys.max() + 1))
    span_x, span_y = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    return (
        max(0, int(np.floor(x1 - margin * span_x))),
        max(0, int(np.floor(y1 - margin * span_y))),
        min(width, int(np.ceil(x2 + margin * span_x))),
        min(height, int(np.ceil(y2 + margin * span_y))),
    )


def _contact_sheet(
    entries: list[
        tuple[
            dict[str, Any],
            Image.Image,
            Image.Image,
            Image.Image,
        ]
    ],
    output: Path,
) -> None:
    cell_width, row_height, text_width = 300, 250, 620
    sheet = Image.new(
        "RGB",
        (3 * cell_width + text_width, row_height * len(entries)),
        (20, 20, 20),
    )
    draw = ImageDraw.Draw(sheet)
    for index, (row, source_panel, overlay_panel, mask_panel) in enumerate(entries):
        y = index * row_height
        for column, panel in enumerate((source_panel, overlay_panel, mask_panel)):
            panel = panel.convert("RGB").copy()
            panel.thumbnail((cell_width - 10, row_height - 10))
            sheet.paste(panel, (column * cell_width + 5, y + 5))
        title = "\n".join(textwrap.wrap(str(row["source_title"]), width=72))
        group = "\n".join(textwrap.wrap(str(row["source_group"]), width=72))
        text = (
            f"{row['asset_id']}\n{title}\n"
            f"class: {row['object_class']}\n"
            f"group: {group}\n"
            f"expected hardness (source hypothesis): {row['expected_hardness']}\n"
            f"SAM scores: {row['sam_scores']}\n"
            f"area {row['mask_area']}  components {row['mask_component_count']}  "
            f"solidity {row['mask_solidity']}\n"
            f"REVIEW: {row['review_status']}"
        )
        draw.multiline_text(
            (3 * cell_width + 8, y + 8),
            text,
            fill=(240, 240, 240),
            spacing=3,
        )
        draw.line(
            (0, y + row_height - 1, sheet.width, y + row_height - 1),
            fill=(80, 80, 80),
        )
    sheet.save(output)


def _source_state(sources: tuple[HardNegativeSource, ...]) -> dict[str, tuple[str, int]]:
    return {
        source.asset_id: (sha256_file(source.path), source.path.stat().st_mtime_ns)
        for source in sources
    }


def _stage_into_directory(args: argparse.Namespace, out: Path) -> list[dict[str, Any]]:
    source_root = args.source_root.resolve()
    sources = load_verified_sources(args.provenance, source_root=source_root)
    prompts = load_box_prompts(args.prompts, sources)
    source_index = {source.asset_id: source for source in sources}
    source_before = _source_state(sources)

    revision, checkpoint = _resolve_cached_checkpoint(args.model)
    checkpoint_sha256 = sha256_file(checkpoint)
    predictor = _load_predictor(args.model, args.device)

    mask_dir, overlay_dir = out / "masks", out / "overlays"
    for directory in (out, mask_dir, overlay_dir):
        directory.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    entries: list[tuple[dict[str, Any], Image.Image, Image.Image, Image.Image]] = []
    for prompt in prompts:
        source = source_index[prompt.asset_id]
        with Image.open(source.path) as opened:
            image = opened.convert("RGB")
        if image.size != (source.width, source.height):
            raise RuntimeError(f"source dimensions changed for {source.asset_id}")
        masks, scores, selected = _segment_box(
            predictor,
            np.asarray(image).copy(),
            prompt.bbox_xyxy,
        )
        mask = _largest_component(masks[selected])
        if not mask.any():
            raise RuntimeError(f"empty selected mask for {source.asset_id}")

        mask_path = mask_dir / f"{source.asset_id}.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        overlay = _overlay(image, mask, prompt.bbox_xyxy)
        overlay_path = overlay_dir / f"{source.asset_id}.png"
        overlay.save(overlay_path)

        quality = analyze_mask(mask)
        containment, area_ratio = _prompt_metrics(mask, prompt.bbox_xyxy)
        row: dict[str, Any] = {
            "segmentation_id": f"hard_open_negative_sam2_v1__{source.asset_id}",
            "asset_id": source.asset_id,
            "source_path": source.local_path,
            "source_sha256": source.sha256,
            "source_byte_size": source.byte_size,
            "source_width": source.width,
            "source_height": source.height,
            "mime_type": source.mime_type,
            "object_class": source.object_class,
            "negative_kind": source.negative_kind,
            "source_group": source.source_group,
            "source_title": source.source_title,
            "landing_url": source.landing_url,
            "original_url": source.original_url,
            "license_id": source.license_id,
            "license_url": source.license_url,
            "author": source.author,
            "identity_confidence": source.identity_confidence,
            "view_quality": source.view_quality,
            "expected_hardness": source.expected_hardness,
            "bbox_xyxy": _canonical_json(prompt.bbox_xyxy),
            "selection_method": SELECTION_METHOD,
            "model_id": args.model,
            "model_revision": revision,
            "model_checkpoint_sha256": checkpoint_sha256,
            "selected_mask_index": selected,
            "sam_scores": _canonical_json(
                [round(float(score), 8) for score in scores]
            ),
            "postprocess": POSTPROCESS,
            "mask_path": str(mask_path.relative_to(out)),
            "mask_sha256": sha256_file(mask_path),
            "overlay_path": str(overlay_path.relative_to(out)),
            "overlay_sha256": sha256_file(overlay_path),
            "mask_prompt_containment_fraction": f"{containment:.8f}",
            "mask_to_prompt_area_ratio": f"{area_ratio:.8f}",
            "mask_area": quality["area"],
            "mask_bbox_xywh": _canonical_json(quality["native_bbox"]),
            "mask_component_count": quality["component_count"],
            "mask_largest_component_fraction": (
                f"{quality['largest_component_fraction']:.8f}"
            ),
            "mask_boundary_complexity": (
                f"{quality['largest_component_boundary_complexity']:.8f}"
            ),
            "mask_solidity": f"{quality['largest_component_solidity']:.8f}",
            "mask_touches_border": str(bool(quality["touches_border"])).lower(),
            "mask_quality_qualified": str(bool(quality["qualified"])).lower(),
            "mask_quality_reasons": _canonical_json(quality["qualification_reasons"]),
            "review_status": REVIEW_STATUS,
            "review_notes": (
                "Requires human inspection of target identity, complete outline, "
                "support/mount exclusion, and background contamination."
            ),
            "evaluation_role": "not_evaluation",
            "bank_inclusion_authorized": "false",
        }
        rows.append(row)

        crop = _review_crop(image.size, prompt.bbox_xyxy, mask)
        source_panel = _prompt_panel(image, prompt.bbox_xyxy).crop(crop)
        overlay_panel = overlay.crop(crop)
        mask_panel = Image.fromarray(mask.astype(np.uint8) * 255).crop(crop)
        entries.append((row, source_panel, overlay_panel, mask_panel))

    manifest_path = out / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    contact_path = out / "contact_sheet.png"
    _contact_sheet(entries, contact_path)

    if _source_state(sources) != source_before:
        raise RuntimeError("source bytes or modification times changed during staging")
    run = {
        "schema_version": SCHEMA_VERSION,
        "purpose": "review_only_hard_negative_still_segmentation",
        "selection_method": SELECTION_METHOD,
        "review_status_default": REVIEW_STATUS,
        "bank_read": False,
        "bank_inclusion_authorized": False,
        "evaluation_inclusion_authorized": False,
        "source_root": str(source_root),
        "provenance_path": str(args.provenance.resolve()),
        "provenance_sha256": sha256_file(args.provenance),
        "prompts_path": str(args.prompts.resolve()),
        "prompts_sha256": sha256_file(args.prompts),
        "verified_registry_source_count": len(sources),
        "selected_prompt_count": len(prompts),
        "model_id": args.model,
        "model_revision": revision,
        "model_checkpoint_path": str(checkpoint),
        "model_checkpoint_sha256": checkpoint_sha256,
        "offline_model_loading": True,
        "device": args.device,
        "manifest_sha256": sha256_file(manifest_path),
        "contact_sheet_sha256": sha256_file(contact_path),
        "source_integrity_verified": True,
    }
    (out / "run.json").write_text(
        json.dumps(run, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return rows


def _safe_relative_file(root: Path, relative: str, *, location: str) -> Path:
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"{location}: path escapes staging tree: {relative!r}") from exc
    if not path.is_file():
        raise ValueError(f"{location}: missing staged file: {relative!r}")
    return path


def _validate_staged_tree(root: Path) -> None:
    run_path = root / "run.json"
    manifest_path = root / "manifest.csv"
    contact_path = root / "contact_sheet.png"
    for path in (run_path, manifest_path, contact_path):
        if not path.is_file():
            raise ValueError(f"incomplete staging tree: missing {path.name}")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("staging run schema mismatch")
    if run.get("bank_read") is not False:
        raise ValueError("review staging cannot read a bank")
    if run.get("bank_inclusion_authorized") is not False:
        raise ValueError("review staging cannot authorize bank inclusion")
    if run.get("evaluation_inclusion_authorized") is not False:
        raise ValueError("review staging cannot authorize evaluation inclusion")
    if run.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("staging manifest hash mismatch")
    if run.get("contact_sheet_sha256") != sha256_file(contact_path):
        raise ValueError("staging contact-sheet hash mismatch")
    with Image.open(contact_path) as contact:
        contact.verify()

    with manifest_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != MANIFEST_FIELDS:
            raise ValueError("staging manifest columns do not match schema")
        rows = list(reader)
    if not rows or len(rows) != run.get("selected_prompt_count"):
        raise ValueError("staging manifest row count mismatch")

    source_root = Path(str(run.get("source_root", ""))).resolve()
    expected_files = {"run.json", "manifest.csv", "contact_sheet.png"}
    seen_assets: set[str] = set()
    for line, row in enumerate(rows, start=2):
        location = f"{manifest_path}:{line}"
        asset_id = row["asset_id"]
        if not asset_id or asset_id in seen_assets:
            raise ValueError(f"{location}: empty or duplicate asset_id")
        seen_assets.add(asset_id)
        if row["selection_method"] != SELECTION_METHOD:
            raise ValueError(f"{location}: selection method mismatch")
        if row["review_status"] != REVIEW_STATUS:
            raise ValueError(f"{location}: review status must remain pending")
        if row["evaluation_role"] != "not_evaluation":
            raise ValueError(f"{location}: staged mask cannot be an evaluation sample")
        if row["bank_inclusion_authorized"] != "false":
            raise ValueError(f"{location}: bank authorization must be false")

        source = _safe_relative_file(source_root, row["source_path"], location=location)
        if sha256_file(source) != row["source_sha256"]:
            raise ValueError(f"{location}: source hash mismatch")
        for path_field, hash_field in (
            ("mask_path", "mask_sha256"),
            ("overlay_path", "overlay_sha256"),
        ):
            staged = _safe_relative_file(root, row[path_field], location=location)
            if sha256_file(staged) != row[hash_field]:
                raise ValueError(f"{location}: {path_field} hash mismatch")
            with Image.open(staged) as image:
                if image.size != (int(row["source_width"]), int(row["source_height"])):
                    raise ValueError(f"{location}: {path_field} dimension mismatch")
                image.verify()
            expected_files.add(str(staged.relative_to(root)))

    actual_files = {
        str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()
    }
    if actual_files != expected_files:
        raise ValueError(
            "staging tree inventory mismatch: "
            f"missing={sorted(expected_files - actual_files)}, "
            f"unexpected={sorted(actual_files - expected_files)}"
        )


def stage(args: argparse.Namespace) -> list[dict[str, Any]]:
    repo = args.repository_root.resolve()
    source_root = args.source_root.resolve()
    provenance = args.provenance.resolve()
    prompts = args.prompts.resolve()

    # This read-only pass identifies and verifies every protected source before
    # a model is loaded or an output transaction starts.
    sources = load_verified_sources(provenance, source_root=source_root)
    load_box_prompts(prompts, sources)
    source_directories = tuple(dict.fromkeys(source.path.parent for source in sources))
    destination = assert_safe_output_path(
        args.out,
        role="hard-negative still-mask staging",
        repository_root=repo,
        protected_artifacts=(
            provenance,
            prompts,
            *source_directories,
            *(source.path for source in sources),
        ),
    )
    destination = assert_review_staging_output(
        destination,
        repository_root=repo,
    )
    rows: list[dict[str, Any]] = []

    def build(temporary: Path) -> None:
        rows.extend(_stage_into_directory(args, temporary))

    publish_directory_transactionally(
        destination,
        overwrite=args.overwrite,
        build=build,
        validate=_validate_staged_tree,
    )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = stage(args)
    print(f"staged {len(rows)} hard-negative masks at {args.out}")
    print(f"review status: {REVIEW_STATUS}")
    print("bank read: false")
    print("bank inclusion authorized: false")
    print("evaluation inclusion authorized: false")


if __name__ == "__main__":
    main()
