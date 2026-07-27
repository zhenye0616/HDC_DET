"""Create a review-only SAM2 mask tranche from byte-pinned Commons photos.

The mode explicitly selects either rows reserved ``candidate_bank`` or rows
reserved ``held_out`` in provenance.csv. It refuses frozen/evaluation/
bank-source output paths, never reads a memory bank, and marks every output as
unauthorized for bank inclusion. Visual review is supplied separately through
``--reviews``; model scores cannot pass a mask.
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

from hdc_det.mask_quality import analyze_mask
from hdc_det.output_safety import assert_safe_output_path
from hdc_det.positive_staging import (
    PromptSpec,
    PositiveSource,
    assert_review_only_output,
    evaluation_query_role,
    load_reserved_sources,
    load_prompts,
    publish_directory_transactionally,
    sha256_file,
    validate_indivisible_group_roles,
)


SCHEMA_VERSION = 2
DEFAULT_MODEL = "facebook/sam2.1-hiera-small"
REVIEW_STATUSES = frozenset(
    {
        "pending_visual_review",
        "staging_pass_display_only",
        "heldout_eval_pass",
        "diagnostic_only_occluded",
        "diagnostic_only_contaminated",
        "diagnostic_only_damaged",
        "visual_reject_contamination",
        "visual_reject_incomplete_outline",
    }
)

MANIFEST_FIELDS = (
    "segmentation_id",
    "staging_mode",
    "asset_id",
    "source_path",
    "source_sha256",
    "source_width",
    "source_height",
    "source_group",
    "reserved_split",
    "identity_confidence",
    "physical_status",
    "view_aspect",
    "license_id",
    "landing_url",
    "target_identity",
    "bbox_xyxy",
    "positive_points",
    "negative_points",
    "intended_use",
    "model_id",
    "model_revision",
    "model_checkpoint_sha256",
    "selected_mask_index",
    "sam_scores",
    "mask_path",
    "mask_sha256",
    "alternative_mask_paths",
    "alternative_mask_sha256s",
    "postprocess",
    "mask_area",
    "mask_bbox_xywh",
    "mask_component_count",
    "mask_largest_component_fraction",
    "mask_boundary_complexity",
    "mask_solidity",
    "mask_touches_border",
    "review_status",
    "review_notes",
    "reviewer",
    "reviewed_utc",
    "evaluation_query_role",
    "bank_inclusion_authorized",
)

MODE_SPLITS = {
    "candidate_staging": "candidate_bank",
    "heldout_eval": "held_out",
}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _protected_source_originals(
    provenance: Path,
    source_root: Path,
) -> tuple[Path, ...]:
    """Resolve every concrete source original listed by provenance, if readable."""

    if not provenance.is_file():
        return ()
    originals: list[Path] = []
    with provenance.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if "local_filename" not in (reader.fieldnames or ()):
            return ()
        for line, row in enumerate(reader, start=2):
            filename = (row.get("local_filename") or "").strip()
            if not filename or Path(filename).name != filename:
                raise ValueError(
                    f"{provenance}:{line}: local_filename must be a root-level name"
                )
            path = (source_root / filename).resolve()
            try:
                path.relative_to(source_root)
            except ValueError as exc:  # pragma: no cover - basename check is stricter
                raise ValueError(f"{provenance}:{line}: source path escapes root") from exc
            originals.append(path)
    return tuple(dict.fromkeys(originals))


def _load_reviews(
    path: Path | None,
    asset_ids: set[str],
    *,
    mode: str,
) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    reviews: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"asset_id", "review_status", "review_notes", "reviewer", "reviewed_utc"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: reviews require columns {sorted(required)}")
        for line, row in enumerate(reader, start=2):
            asset_id = (row.get("asset_id") or "").strip()
            status = (row.get("review_status") or "").strip()
            notes = (row.get("review_notes") or "").strip()
            reviewer = (row.get("reviewer") or "").strip()
            reviewed_utc = (row.get("reviewed_utc") or "").strip()
            if asset_id not in asset_ids or asset_id in reviews:
                raise ValueError(f"{path}:{line}: unknown or duplicate asset_id")
            if status not in REVIEW_STATUSES - {"pending_visual_review"}:
                raise ValueError(f"{path}:{line}: invalid final review_status")
            if mode == "heldout_eval" and status == "staging_pass_display_only":
                raise ValueError(f"{path}:{line}: candidate staging pass is invalid in heldout mode")
            if mode == "candidate_staging" and status == "heldout_eval_pass":
                raise ValueError(f"{path}:{line}: heldout evaluation pass is invalid in candidate mode")
            if not notes or not reviewer or not reviewed_utc:
                raise ValueError(f"{path}:{line}: review provenance cannot be empty")
            reviews[asset_id] = {
                "review_status": status,
                "review_notes": notes,
                "reviewer": reviewer,
                "reviewed_utc": reviewed_utc,
            }
    missing = asset_ids - set(reviews)
    if missing:
        raise ValueError(f"{path}: final reviews missing {sorted(missing)}")
    return reviews


def _resolve_cached_checkpoint(model_id: str) -> tuple[str, Path]:
    from huggingface_hub.constants import HF_HUB_CACHE

    model_dir = Path(HF_HUB_CACHE) / ("models--" + model_id.replace("/", "--"))
    ref = model_dir / "refs" / "main"
    if not ref.is_file():
        raise RuntimeError(f"cached model ref not found: {ref}")
    revision = ref.read_text(encoding="utf-8").strip()
    snapshot = model_dir / "snapshots" / revision
    checkpoints = sorted(snapshot.glob("*.pt"))
    if len(checkpoints) != 1:
        raise RuntimeError(f"expected one cached checkpoint in {snapshot}")
    return revision, checkpoints[0].resolve()


def _load_predictor(model_id: str, device: str) -> Any:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    return SAM2ImagePredictor.from_pretrained(model_id, device=device)


def _segment(
    predictor: Any,
    image: np.ndarray,
    prompt: PromptSpec,
) -> tuple[np.ndarray, np.ndarray, int]:
    import torch

    points = np.asarray(prompt.positive_points + prompt.negative_points, dtype=np.float32)
    labels = np.asarray(
        [1] * len(prompt.positive_points) + [0] * len(prompt.negative_points),
        dtype=np.int32,
    )
    with torch.inference_mode():
        predictor.set_image(image)
        masks, scores, _ = predictor.predict(
            point_coords=points,
            point_labels=labels,
            box=np.asarray(prompt.bbox_xyxy, dtype=np.float32),
            multimask_output=True,
        )
    masks = np.asarray(masks, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    if masks.shape[0] != 3 or scores.shape[0] != 3:
        raise RuntimeError("SAM2 multimask output did not contain three candidates")
    selected = (
        int(np.argmax(scores))
        if prompt.selected_mask_index is None
        else int(prompt.selected_mask_index)
    )
    return masks, scores, selected


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Remove disconnected segmentation islands without altering the outline."""

    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    if count <= 1:
        return np.asarray(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())[1:]
    return labels == int(np.argmax(sizes) + 1)


def _crop_box(image: Image.Image, mask: np.ndarray, margin: float = 0.08) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return (0, 0, image.width, image.height)
    width, height = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    mx, my = int(width * margin), int(height * margin)
    return (
        max(0, int(xs.min()) - mx),
        max(0, int(ys.min()) - my),
        min(image.width, int(xs.max()) + 1 + mx),
        min(image.height, int(ys.max()) + 1 + my),
    )


def _preview(image: Image.Image, mask: np.ndarray, prompt: PromptSpec) -> tuple[Image.Image, Image.Image]:
    rgb = np.asarray(image).copy()
    boundary = mask & ~ndimage.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool))
    rgb[mask] = (0.62 * rgb[mask] + 0.38 * np.asarray([25, 245, 70])).astype(np.uint8)
    rgb[boundary] = np.asarray([255, 30, 30], dtype=np.uint8)
    overlay = Image.fromarray(rgb)
    draw = ImageDraw.Draw(overlay)
    draw.rectangle(prompt.bbox_xyxy, outline=(255, 210, 20), width=3)
    for x, y in prompt.positive_points:
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(25, 255, 25), outline=(0, 0, 0))
    for x, y in prompt.negative_points:
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(255, 25, 25), outline=(0, 0, 0))
    crop = _crop_box(image, mask)
    return overlay.crop(crop), Image.fromarray(mask.astype(np.uint8) * 255).crop(crop)


def _contact_sheet(
    entries: list[tuple[dict[str, Any], Image.Image, Image.Image, Image.Image]],
    output: Path,
) -> None:
    cell_w, row_h, text_w = 300, 250, 650
    sheet = Image.new("RGB", (3 * cell_w + text_w, row_h * len(entries)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for index, (row, source, overlay, silhouette) in enumerate(entries):
        y = index * row_h
        for column, panel in enumerate((source, overlay, silhouette)):
            panel = panel.copy().convert("RGB")
            panel.thumbnail((cell_w - 10, row_h - 10))
            sheet.paste(panel, (column * cell_w + 5, y + 5))
        notes = "\n".join(textwrap.wrap(row["review_notes"], width=90))
        group = "\n".join(textwrap.wrap(row["source_group"], width=72))
        text = (
            f"{row['asset_id']}  mask m{row['selected_mask_index']}\n"
            f"{row['physical_status']}\n"
            f"group: {group}\n"
            f"SAM scores: {row['sam_scores']}\n"
            f"area {row['mask_area']}  components {row['mask_component_count']}  "
            f"solidity {row['mask_solidity']}\n"
            f"REVIEW: {row['review_status']}\n{notes}"
        )
        draw.multiline_text((3 * cell_w + 8, y + 8), text, fill=(240, 240, 240), spacing=3)
        draw.line((0, y + row_h - 1, sheet.width, y + row_h - 1), fill=(80, 80, 80))
    sheet.save(output)


def _stage_into_directory(
    args: argparse.Namespace,
    out: Path,
) -> list[dict[str, Any]]:
    """Build one complete unpublished staging tree at ``out``."""

    source_root = args.source_root.resolve()
    reserved_split = MODE_SPLITS[args.mode]
    sources = load_reserved_sources(
        args.provenance,
        reserved_split=reserved_split,
        source_root=source_root,
    )
    prompts = load_prompts(args.prompts, sources)
    prompt_index = {prompt.asset_id: prompt for prompt in prompts}
    reviews = _load_reviews(
        args.reviews,
        {source.asset_id for source in sources},
        mode=args.mode,
    )
    if args.mode == "heldout_eval" and reviews:
        validate_indivisible_group_roles(
            sources,
            {
                asset_id: review["review_status"]
                for asset_id, review in reviews.items()
            },
        )
    source_before = {
        source.asset_id: (sha256_file(source.path), source.path.stat().st_mtime_ns)
        for source in sources
    }

    revision, checkpoint = _resolve_cached_checkpoint(args.model)
    checkpoint_sha256 = sha256_file(checkpoint)
    predictor = _load_predictor(args.model, args.device)

    mask_dir, alternative_dir, preview_dir = out / "masks", out / "alternatives", out / "previews"
    for directory in (out, mask_dir, alternative_dir, preview_dir):
        directory.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    entries: list[tuple[dict[str, Any], Image.Image, Image.Image, Image.Image]] = []
    for source in sources:
        prompt = prompt_index[source.asset_id]
        image = Image.open(source.path).convert("RGB")
        if image.size != (source.width, source.height):
            raise RuntimeError(f"source dimensions changed for {source.asset_id}")
        masks, scores, selected = _segment(predictor, np.asarray(image).copy(), prompt)
        alternative_paths: list[str] = []
        alternative_hashes: list[str] = []
        for index, candidate in enumerate(masks):
            path = alternative_dir / f"{source.asset_id}__m{index}.png"
            Image.fromarray(candidate.astype(np.uint8) * 255).save(path)
            alternative_paths.append(str(path.relative_to(out)))
            alternative_hashes.append(sha256_file(path))
        mask = _largest_component(masks[selected])
        if not mask.any():
            raise RuntimeError(f"empty selected mask for {source.asset_id}")
        mask_path = mask_dir / f"{source.asset_id}.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        quality = analyze_mask(mask)
        review = reviews.get(
            source.asset_id,
            {
                "review_status": "pending_visual_review",
                "review_notes": "Requires human inspection of outline and contamination.",
                "reviewer": "",
                "reviewed_utc": "",
            },
        )
        status = review["review_status"]
        query_role = evaluation_query_role(status)
        row: dict[str, Any] = {
            "segmentation_id": f"commons_positive_sam2_v1__{source.asset_id}",
            "staging_mode": args.mode,
            "asset_id": source.asset_id,
            "source_path": str(source.path.relative_to(source_root)),
            "source_sha256": source.sha256,
            "source_width": source.width,
            "source_height": source.height,
            "source_group": source.source_group,
            "reserved_split": source.reserved_split,
            "identity_confidence": source.identity_confidence,
            "physical_status": source.physical_status,
            "view_aspect": source.view_aspect,
            "license_id": source.license_id,
            "landing_url": source.landing_url,
            "target_identity": "shahed-136",
            "bbox_xyxy": _canonical_json(prompt.bbox_xyxy),
            "positive_points": _canonical_json(prompt.positive_points),
            "negative_points": _canonical_json(prompt.negative_points),
            "intended_use": prompt.intended_use,
            "model_id": args.model,
            "model_revision": revision,
            "model_checkpoint_sha256": checkpoint_sha256,
            "selected_mask_index": selected,
            "sam_scores": _canonical_json([round(float(score), 8) for score in scores]),
            "mask_path": str(mask_path.relative_to(out)),
            "mask_sha256": sha256_file(mask_path),
            "alternative_mask_paths": _canonical_json(alternative_paths),
            "alternative_mask_sha256s": _canonical_json(alternative_hashes),
            "postprocess": "largest_8_connected_component_only_v1",
            "mask_area": quality["area"],
            "mask_bbox_xywh": _canonical_json(quality["native_bbox"]),
            "mask_component_count": quality["component_count"],
            "mask_largest_component_fraction": f"{quality['largest_component_fraction']:.8f}",
            "mask_boundary_complexity": f"{quality['largest_component_boundary_complexity']:.8f}",
            "mask_solidity": f"{quality['largest_component_solidity']:.8f}",
            "mask_touches_border": str(bool(quality["touches_border"])).lower(),
            **review,
            "evaluation_query_role": query_role,
            "bank_inclusion_authorized": "false",
        }
        rows.append(row)
        overlay, silhouette = _preview(image, mask, prompt)
        overlay.save(preview_dir / f"{source.asset_id}__overlay.png")
        silhouette.save(preview_dir / f"{source.asset_id}__silhouette.png")
        crop = image.crop(_crop_box(image, mask))
        entries.append((row, crop, overlay, silhouette))

    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    _contact_sheet(entries, out / "contact_sheet.png")

    source_after = {
        source.asset_id: (sha256_file(source.path), source.path.stat().st_mtime_ns)
        for source in sources
    }
    if source_after != source_before:
        raise RuntimeError("source photo bytes or modification times changed during staging")
    run = {
        "schema_version": SCHEMA_VERSION,
        "purpose": (
            "heldout_evaluation_only_positive_segmentation"
            if args.mode == "heldout_eval"
            else "review_only_positive_segmentation_staging"
        ),
        "staging_mode": args.mode,
        "selected_reserved_split": reserved_split,
        "bank_inclusion_authorized": False,
        "source_root": str(source_root),
        "provenance_path": str(args.provenance.resolve()),
        "provenance_sha256": sha256_file(args.provenance),
        "prompts_path": str(args.prompts.resolve()),
        "prompts_sha256": sha256_file(args.prompts),
        "reviews_path": "" if args.reviews is None else str(args.reviews.resolve()),
        "reviews_sha256": "" if args.reviews is None else sha256_file(args.reviews),
        "model_id": args.model,
        "model_revision": revision,
        "model_checkpoint_path": str(checkpoint),
        "model_checkpoint_sha256": checkpoint_sha256,
        "device": args.device,
        "manifest_sha256": sha256_file(out / "manifest.csv"),
        "contact_sheet_sha256": sha256_file(out / "contact_sheet.png"),
        "selected_count": len(rows),
        "candidate_segmented_count": len(rows) if args.mode == "candidate_staging" else 0,
        "held_out_segmented_count": len(rows) if args.mode == "heldout_eval" else 0,
        "source_integrity_verified": True,
    }
    (out / "run.json").write_text(
        json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8"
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
    """Hash/decode the entire unpublished tree and reject extra files."""

    run_path = root / "run.json"
    manifest_path = root / "manifest.csv"
    contact_path = root / "contact_sheet.png"
    for path in (run_path, manifest_path, contact_path):
        if not path.is_file():
            raise ValueError(f"incomplete staging tree: missing {path.name}")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("staging run schema mismatch")
    if run.get("bank_inclusion_authorized") is not False:
        raise ValueError("staging run cannot authorize bank inclusion")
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
    if len(rows) != run.get("selected_count") or not rows:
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
        if row["staging_mode"] != run.get("staging_mode"):
            raise ValueError(f"{location}: staging mode mismatch")
        if row["reserved_split"] != run.get("selected_reserved_split"):
            raise ValueError(f"{location}: reserved split mismatch")
        if row["bank_inclusion_authorized"] != "false":
            raise ValueError(f"{location}: bank authorization must be false")
        source_path = _safe_relative_file(
            source_root, row["source_path"], location=location
        )
        if sha256_file(source_path) != row["source_sha256"]:
            raise ValueError(f"{location}: source hash mismatch")

        mask_path = _safe_relative_file(root, row["mask_path"], location=location)
        if sha256_file(mask_path) != row["mask_sha256"]:
            raise ValueError(f"{location}: selected mask hash mismatch")
        with Image.open(mask_path) as mask_image:
            mask_image.verify()
        expected_files.add(str(mask_path.relative_to(root)))

        alternative_paths = json.loads(row["alternative_mask_paths"])
        alternative_hashes = json.loads(row["alternative_mask_sha256s"])
        if len(alternative_paths) != 3 or len(alternative_hashes) != 3:
            raise ValueError(f"{location}: expected exactly three SAM alternatives")
        for relative, expected_hash in zip(alternative_paths, alternative_hashes):
            alternative = _safe_relative_file(root, relative, location=location)
            if sha256_file(alternative) != expected_hash:
                raise ValueError(f"{location}: alternative mask hash mismatch")
            with Image.open(alternative) as alternative_image:
                alternative_image.verify()
            expected_files.add(str(alternative.relative_to(root)))

        for suffix in ("overlay", "silhouette"):
            relative = f"previews/{asset_id}__{suffix}.png"
            preview = _safe_relative_file(root, relative, location=location)
            with Image.open(preview) as preview_image:
                preview_image.verify()
            expected_files.add(str(preview.relative_to(root)))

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
    protected_inputs: tuple[Path, ...] = (
        provenance,
        prompts,
        *((args.reviews.resolve(),) if args.reviews is not None else ()),
        *_protected_source_originals(provenance, source_root),
    )
    destination = assert_safe_output_path(
        args.out,
        role="Commons positive-mask staging",
        repository_root=repo,
        protected_artifacts=protected_inputs,
    )
    destination = assert_review_only_output(
        destination, source_root=source_root, repository_root=repo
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
    parser.add_argument(
        "--mode",
        choices=tuple(MODE_SPLITS),
        default="candidate_staging",
        help="explicitly choose candidate staging or held-out evaluation-only inputs",
    )
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = stage(args)
    statuses: dict[str, int] = {}
    for row in rows:
        status = str(row["review_status"])
        statuses[status] = statuses.get(status, 0) + 1
    print(f"staged {len(rows)} {args.mode} source masks at {args.out}")
    print(f"candidate segmented: {len(rows) if args.mode == 'candidate_staging' else 0}")
    print(f"held-out segmented: {len(rows) if args.mode == 'heldout_eval' else 0}")
    print("bank inclusion authorized: false")
    print("statuses: " + ", ".join(f"{k}={v}" for k, v in sorted(statuses.items())))


if __name__ == "__main__":
    main()
