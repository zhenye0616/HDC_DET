"""Annotated-frame renderer for video ingestion output."""
from PIL import Image, ImageDraw


COLORS = {"MATCH_STRICT": (0, 200, 0), "MATCH_LOOSE": (255, 140, 0),
          "REJECT": (140, 140, 140)}
MOTION_COLOR = (70, 140, 255)
TRACK_CONFIRMED = (0, 220, 80)


def _rect(draw, bbox, color, width=1):
    x, y, w, h = [int(v) for v in bbox]
    draw.rectangle((x, y, x + w, y + h), outline=color, width=width)


def render_frame(frame_rgb, motion_boxes, seg_records, tracks, history):
    # fromarray already copies RGB uint8 data into a new "RGB" image.
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)

    # Clean operator view: no motion boxes, proposal boxes, trails, or labels.
    # Draw HDC non-reject candidates even before temporal confirmation; the
    # track state still separates candidate display from confirmed identity.
    for t in tracks:
        verdict = getattr(t, "verdict_best", None)
        if verdict not in ("MATCH_STRICT", "MATCH_LOOSE"):
            continue
        if not getattr(t, "pos_fresh", True):
            continue          # coasting without recent SAM support
        _rect(draw, t.bbox, COLORS.get(verdict, TRACK_CONFIRMED), width=2)

    return img
