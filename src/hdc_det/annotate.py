"""Annotated-frame renderer for the leaned SAM2 + HDC-bank pipeline.

One record per frame (from pipeline.segment_and_match): the propagated SAM2
mask plus its bank verdict. The overlay is the mask silhouette + bbox colored
by verdict, with the score labeled. No motion boxes, tracks, or trails exist
in the leaned pipeline, so none are drawn.
"""
from PIL import Image, ImageDraw

COLORS = {"MATCH_STRICT": (0, 200, 0), "MATCH_LOOSE": (255, 200, 40),
          "REJECT": (220, 60, 60), "TRACK_CONFIRMED": (89, 199, 219)}


def render_frame(frame_rgb, record):
    """RGB frame + one per-frame record -> annotated PIL image.

    `record` is a pipeline.segment_and_match row: {index, bbox, area, and
    (when a mask matched) score, verdict, pose, polygon}. A record with
    bbox=None (no mask / blown / empty) renders the bare frame.
    """
    img = Image.fromarray(frame_rgb)
    verdict = record.get("verdict")
    bbox = record.get("bbox")
    track_confirmed = bool(record.get("track_confirmed"))
    if bbox is None or (not verdict and not track_confirmed):
        return img
    draw = ImageDraw.Draw(img)
    color = (
        COLORS["TRACK_CONFIRMED"]
        if track_confirmed
        else COLORS.get(verdict, COLORS["REJECT"])
    )
    poly = record.get("polygon")
    if poly and len(poly) >= 3:
        draw.polygon([(int(x), int(y)) for x, y in poly], outline=color)
    x, y, w, h = [int(v) for v in bbox]
    draw.rectangle((x, y, x + w, y + h), outline=color, width=2)
    label = (
        f"CONFIRMED {record.get('score', 0):.2f} recheck"
        if track_confirmed
        else f"{record.get('score', 0):.2f} {verdict}"
    )
    draw.text((x, max(0, y - 12)), label, fill=color)
    return img
