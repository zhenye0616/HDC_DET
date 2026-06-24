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

    # Signal only: bank matches + confirmed tracks. Motion boxes, SAM REJECTs,
    # and tentative tracks are suppressed so genuine targets aren't buried.
    for seg in seg_records:
        if seg["verdict"] == "REJECT":
            continue
        color = COLORS.get(seg["verdict"], COLORS["REJECT"])
        _rect(draw, seg["bbox"], color, width=3)

    # Object boxes only: confirmed-track bbox, no history trails or id labels.
    for t in tracks:
        if t.state != "confirmed":
            continue
        _rect(draw, t.bbox, TRACK_CONFIRMED, width=2)

    return img
