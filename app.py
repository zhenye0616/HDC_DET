"""Simple web UI for the SAM -> HDC detection pipeline.

Run:  uv run python app.py        (serves on http://127.0.0.1:7860)

Upload an image; every SAM segment is queried against the memory bank and
drawn color-coded: green = MATCH_STRICT, orange = MATCH_LOOSE,
gray = REJECT. SAM segment-quality and the HDC thresholds are exposed as
sliders (the environment-policy knobs).
"""

import json
import os

import numpy as np
import gradio as gr
import torch
from PIL import Image, ImageDraw
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

import detect  # noqa: F401  (applies the SAM-on-MPS float64 monkeypatch)
from hdc import Bank, normalize_mask

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
COLORS = {"MATCH_STRICT": (0, 200, 0), "MATCH_LOOSE": (255, 140, 0),
          "REJECT": (130, 130, 130)}

print(f"loading bank + SAM (device={DEVICE}) ...")
BANK = Bank.load("bank.npz")
SAM = sam_model_registry["vit_b"](checkpoint="checkpoints/sam_vit_b_01ec64.pth")
SAM.to(DEVICE)
print("ready")


def run(image, pred_iou, stability, strict_thr, loose_thr, min_area,
        show_rejects):
    if image is None:
        return None, []
    arr = np.asarray(Image.fromarray(image).convert("RGB"))
    gen = SamAutomaticMaskGenerator(SAM, points_per_side=32,
                                    pred_iou_thresh=pred_iou,
                                    stability_score_thresh=stability,
                                    min_mask_region_area=0)
    masks = gen.generate(arr)

    frame_area = arr.shape[0] * arr.shape[1]
    rows = []
    for m in masks:
        if m["area"] < min_area or m["area"] > 0.5 * frame_area:
            continue
        v = normalize_mask(m["segmentation"])
        if v is None:
            continue
        score = float((BANK.M @ BANK.encoder.encode(v)[0]).max())
        if score >= strict_thr:
            verdict = "MATCH_STRICT"
        elif score >= loose_thr:
            verdict = "MATCH_LOOSE"
        else:
            verdict = "REJECT"
        x, y, w, h = [int(b) for b in m["bbox"]]
        rows.append([verdict, round(score, 3), f"{x},{y} {w}x{h}",
                     int(m["area"])])

    rows.sort(key=lambda r: -r[1])
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    for verdict, score, bbox, area in reversed(rows):
        x, y = [int(s) for s in bbox.split()[0].split(",")]
        w, h = [int(s) for s in bbox.split()[1].split("x")]
        if verdict == "REJECT" and not show_rejects:
            continue
        c = COLORS[verdict]
        d.rectangle((x, y, x + w, y + h), outline=c,
                    width=1 if verdict == "REJECT" else 3)
        if verdict != "REJECT":
            d.text((x, max(0, y - 12)), f"{score:.2f}", fill=c)
    if not show_rejects:
        rows = [r for r in rows if r[0] != "REJECT"]
    return img, rows


with gr.Blocks(title="HDC Drone Detection") as demo:
    gr.Markdown("## Segmentation-Driven HDC Drone Detection\n"
                "SAM segments the frame; every segment silhouette is "
                "matched against the Shahed-136 memory bank "
                "(3,744 rendered views).")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(label="Input frame")
            with gr.Accordion("SAM segment quality (environment policy)",
                              open=False):
                pred_iou = gr.Slider(0.5, 0.95, 0.88, step=0.01,
                                     label="pred IoU threshold "
                                           "(lower = fog/low-contrast)")
                stability = gr.Slider(0.7, 0.98, 0.92, step=0.01,
                                      label="stability threshold")
            with gr.Accordion("HDC match thresholds", open=False):
                strict = gr.Slider(0.5, 0.95, 0.78, step=0.01,
                                   label="strict (high confidence)")
                loose = gr.Slider(0.2, 0.7, 0.48, step=0.01,
                                  label="loose (track & re-query)")
            min_area = gr.Slider(10, 500, 40, step=10,
                                 label="min segment area (px)")
            show_rej = gr.Checkbox(False, label="show rejected segments")
            btn = gr.Button("Detect", variant="primary")
            scenes_json = "demo_scenes/scenes.json"
            if os.path.exists(scenes_json):
                with open(scenes_json) as f:
                    scenes = json.load(f)
                gr.Examples(
                    examples=[[os.path.join("demo_scenes", s["file"]),
                               s["sliders"]["pred_iou"],
                               s["sliders"]["stability"],
                               s["sliders"]["strict"],
                               s["sliders"]["loose"]]
                              for s in scenes],
                    inputs=[inp, pred_iou, stability, strict, loose],
                    label="Demo scenes (pre-verified)",
                    example_labels=[s["caption"] for s in scenes])
        with gr.Column(scale=2):
            out_img = gr.Image(label="Annotated")
            out_tbl = gr.Dataframe(
                headers=["verdict", "score", "bbox", "area"],
                label="Candidates (sorted by score)")
    btn.click(run, [inp, pred_iou, stability, strict, loose, min_area,
                    show_rej], [out_img, out_tbl])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
