"""Extract filled silhouettes from orthographic drawing sheets.

Technical drawings are clean filled shapes on a white background — more
reliably segmented by threshold + hole-fill + connected components than by
SAM2. Each large component becomes a candidate silhouette; a contact sheet
lets you keep the airframe views and drop scale bars / text / prop discs.

    uv run python tools/extract_ortho.py --sheet drawing.jpg \
        --origin ortho335 --out data/bank_sources/harvest/ortho335 \
        [--min-frac 0.01] [--fill]

Outputs sil/<origin>__c<NN>.png + contact_sheet.png + accept.txt (same
curation contract as harvest_silhouettes.py).
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--origin", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-frac", type=float, default=0.008,
                    help="min component bbox area as fraction of sheet")
    ap.add_argument("--white", type=int, default=244,
                    help="pixels brighter than this (all channels) = background")
    ap.add_argument("--fill", action="store_true",
                    help="fill interior holes (needed for outline-only wings)")
    args = ap.parse_args()

    img = Image.open(args.sheet).convert("RGB")
    arr = np.asarray(img)
    H, W = arr.shape[:2]
    fg = ~np.all(arr >= args.white, axis=2)      # not near-white
    fg = ndimage.binary_closing(fg, iterations=2)
    if args.fill:
        fg = ndimage.binary_fill_holes(fg)

    lbl, n = ndimage.label(fg)
    sil_dir = os.path.join(args.out, "sil")
    os.makedirs(sil_dir, exist_ok=True)
    min_area = args.min_frac * H * W

    entries = []
    for i in range(1, n + 1):
        comp = lbl == i
        ys, xs = np.nonzero(comp)
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if bw * bh < min_area:
            continue
        # drop near-full-sheet frames and thin rules (scale bars)
        if bw > 0.95 * W and bh > 0.95 * H:
            continue
        if min(bw, bh) < 12:
            continue
        m = comp[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        if args.fill:
            m = ndimage.binary_fill_holes(m)
        entries.append((i, m, (bw, bh)))

    if not entries:
        raise SystemExit("no components found; adjust --min-frac/--white")

    entries.sort(key=lambda e: -e[1].sum())
    from hdc_det.hdc import Bank
    from hdc_det import paths
    bank = Bank.load(paths.BANK_PATH)

    saved = []
    for k, (_, m, (bw, bh)) in enumerate(entries):
        name = f"{args.origin}__c{k:02d}.png"
        Image.fromarray(m.astype(np.uint8) * 255).save(
            os.path.join(sil_dir, name))
        q = bank.query(m)
        saved.append((name, m, bw, bh, q[0] if q else 0.0))
        print(f"  {name}: {bw}x{bh}px, bank {q[0] if q else 0:.3f}")

    cell = 200
    sheet = Image.new("RGB", (2 * cell, cell * len(saved)), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for k, (name, m, bw, bh, sc) in enumerate(saved):
        y0 = k * cell
        sil = Image.fromarray(m.astype(np.uint8) * 255).convert("RGB")
        sil.thumbnail((cell - 10, cell - 10))
        sheet.paste(sil, (5, y0 + 5))
        draw.text((cell + 8, y0 + 8),
                  f"{name}\n{bw}x{bh}\nbank {sc:.3f}", fill=(240, 240, 240))
    sheet.save(os.path.join(args.out, "contact_sheet.png"))
    with open(os.path.join(args.out, "accept.txt"), "w") as f:
        f.write("# Prefix '#' to reject. Keep airframe views, drop text/bars.\n")
        for name, *_ in saved:
            f.write(name + "\n")
    print(f"{len(saved)} components -> {sil_dir}; curate contact_sheet.png")


if __name__ == "__main__":
    main()
