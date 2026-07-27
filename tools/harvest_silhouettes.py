"""Extract curated Shahed silhouettes from still images for bank building.

Input: a directory of photos plus a boxes JSON giving one drone bounding box
per image (original pixel coords):

    {"photo1.jpg": [x1, y1, x2, y2], ...}

For each image: SAM2 box-prompt -> largest-component mask -> silhouette PNG,
plus a curation contact sheet showing source crop | silhouette | current-bank
score so bad extractions are easy to reject before they enter the bank.

    uv run python tools/harvest_silhouettes.py \
        --images data/bank_sources/raw/photos \
        --boxes data/bank_sources/raw/photos/boxes.json \
        --origin webphoto --out data/bank_sources/harvest/photos

Outputs under --out:
    sil/<origin>__<name>.png    silhouette masks (L, 0/255)
    preview/<name>.png          source crop with mask overlay
    contact_sheet.png           curation grid
    accept.txt                  one filename per line; comment out (#) to
                                reject, then pass the dir to build_bank.py
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw

from hdc_det import paths
from hdc_det.hdc import Bank


def _largest_component(mask):
    """Largest connected component of a boolean mask (silhouette cleanup)."""
    from scipy import ndimage
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return mask
    lbl, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, lbl, range(1, n + 1))
    return lbl == (int(np.argmax(sizes)) + 1)


def load_predictor(device):
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    model = os.environ.get("HDC_SAM2_HF_MODEL", "facebook/sam2.1-hiera-tiny")
    return SAM2ImagePredictor.from_pretrained(model, device=device)


def extract(predictor, img_rgb, box):
    import torch
    with torch.inference_mode():
        predictor.set_image(img_rgb)
        masks, scores, _ = predictor.predict(
            box=np.asarray(box, dtype=np.float32), multimask_output=True)
    best = int(np.argmax(scores))
    return _largest_component(masks[best] > 0.5), float(scores[best])


def crop_with_margin(img, box, margin=0.25):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    mx, my = int(w * margin), int(h * margin)
    return (max(0, int(x1) - mx), max(0, int(y1) - my),
            min(img.width, int(x2) + mx), min(img.height, int(y2) + my))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--origin", required=True,
                    help="provenance tag; silhouettes named <origin>__<img>.png")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import torch
    device = args.device or ("mps" if torch.backends.mps.is_available()
                             else "cpu")
    boxes = json.load(open(args.boxes))
    sil_dir = os.path.join(args.out, "sil")
    prev_dir = os.path.join(args.out, "preview")
    os.makedirs(sil_dir, exist_ok=True)
    os.makedirs(prev_dir, exist_ok=True)

    predictor = load_predictor(device)
    bank = Bank.load(paths.BANK_PATH)

    entries = []
    for name, box in sorted(boxes.items()):
        path = os.path.join(args.images, name)
        if not os.path.exists(path):
            print(f"  SKIP missing image: {name}")
            continue
        img = Image.open(path).convert("RGB")
        mask, sam_score = extract(predictor, np.asarray(img), box)
        if mask is None or not mask.any():
            print(f"  SKIP empty mask: {name}")
            continue
        stem = os.path.splitext(name)[0]
        sil_name = f"{args.origin}__{stem}.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(
            os.path.join(sil_dir, sil_name))

        q = bank.query(mask)
        hdc_score = q[0] if q else 0.0

        cbox = crop_with_margin(img, box)
        crop = img.crop(cbox).copy()
        overlay = np.asarray(crop).copy()
        sub = mask[cbox[1]:cbox[3], cbox[0]:cbox[2]]
        overlay[sub] = (0.5 * overlay[sub] + 0.5 * np.array([60, 255, 60])
                        ).astype(np.uint8)
        Image.fromarray(overlay).save(os.path.join(prev_dir, f"{stem}.png"))
        entries.append((sil_name, stem, hdc_score, sam_score,
                        Image.fromarray(overlay), mask))
        print(f"  {sil_name}: sam {sam_score:.2f}, bank_v1 {hdc_score:.3f}")

    if not entries:
        raise SystemExit("no silhouettes extracted")

    # contact sheet: one row per entry -> [source overlay | silhouette | text]
    cell = 200
    sheet = Image.new("RGB", (3 * cell, cell * len(entries)), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for i, (sil_name, stem, hdc_score, sam_score, overlay, mask) in \
            enumerate(entries):
        y0 = i * cell
        ov = overlay.copy()
        ov.thumbnail((cell, cell))
        sheet.paste(ov, (0, y0))
        ys, xs = np.nonzero(mask)
        m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        sil = Image.fromarray(m.astype(np.uint8) * 255).convert("RGB")
        sil.thumbnail((cell - 10, cell - 10))
        sheet.paste(sil, (cell + 5, y0 + 5))
        draw.text((2 * cell + 8, y0 + 8),
                  f"{sil_name}\nbank_v1 {hdc_score:.3f}\nsam {sam_score:.2f}",
                  fill=(240, 240, 240))
    sheet.save(os.path.join(args.out, "contact_sheet.png"))

    with open(os.path.join(args.out, "accept.txt"), "w") as f:
        f.write("# One silhouette per line. Prefix a line with '#' to "
                "reject it.\n")
        for sil_name, *_ in entries:
            f.write(sil_name + "\n")
    print(f"{len(entries)} silhouettes -> {sil_dir}")
    print(f"curate via {os.path.join(args.out, 'contact_sheet.png')} + "
          f"accept.txt")


if __name__ == "__main__":
    main()
