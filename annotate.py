"""Annotated-frame renderer for video ingestion output."""
from PIL import Image, ImageDraw

from detect import COLORS


MOTION_COLOR = (70, 140, 255)
TRACK_CONFIRMED = (0, 220, 80)
TRACK_TENTATIVE = (190, 190, 190)


def _rect(draw, bbox, color, width=1):
    x, y, w, h = [int(v) for v in bbox]
    draw.rectangle((x, y, x + w, y + h), outline=color, width=width)


def render_frame(frame_rgb, motion_boxes, seg_records, tracks, history):
    img = Image.fromarray(frame_rgb).convert("RGB")
    draw = ImageDraw.Draw(img)

    for box in motion_boxes:
        _rect(draw, box, MOTION_COLOR, width=1)

    for seg in sorted(seg_records, key=lambda r: r["verdict"] == "REJECT",
                      reverse=True):
        color = COLORS.get(seg["verdict"], COLORS["REJECT"])
        width = 1 if seg["verdict"] == "REJECT" else 3
        _rect(draw, seg["bbox"], color, width=width)

    for t in tracks:
        color = TRACK_CONFIRMED if t.state == "confirmed" else TRACK_TENTATIVE
        _rect(draw, t.bbox, color, width=2)
        x, y, _w, _h = [int(v) for v in t.bbox]
        draw.text((x, max(0, y - 12)), f"#{t.id}", fill=color)
        path = history.get(t.id, [])
        if len(path) >= 2:
            draw.line([tuple(p) for p in path], fill=color, width=2)

    return img
