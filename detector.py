"""Out-of-box drone detector front-end (no training).

A COCO-pretrained YOLO proposes flying-object boxes; the HDC memory bank then
matches each box's silhouette to name the TYPE/pose. YOLO does detection; the
bank does identification -- the separation we validated on real footage.

Future hook (not built yet): if YOLO recall on tiny/low-contrast drones is
insufficient, add an HDC/motion signal-processing stage BEFORE YOLO to sharpen
ROIs (contrast-enhance candidate regions) so YOLO sees them clearly.
"""
import numpy as np

# COCO classes that a drone/UAV plausibly fires as. Detection only needs
# "flying-object here"; the bank decides the actual type.
FLYING_CLASSES = {"airplane", "bird", "kite"}


def flying_detections(rows, conf_thr=0.15, classes=FLYING_CLASSES):
    """Filter raw detector rows to flying-object boxes in (x,y,w,h) form.

    rows: iterable of (class_name, conf, (x0, y0, x1, y1)).
    Returns list of {bbox:[x,y,w,h], score, cls} sorted by score desc.
    """
    out = []
    for cls, conf, (x0, y0, x1, y1) in rows:
        if cls not in classes or conf < conf_thr:
            continue
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        if x1 <= x0 or y1 <= y0:
            continue
        out.append({"bbox": [x0, y0, x1 - x0, y1 - y0],
                    "score": float(conf), "cls": cls})
    out.sort(key=lambda d: -d["score"])
    return out


def _crop_box(frame_rgb, bbox, pad):
    H, W = frame_rgb.shape[:2]
    x, y, w, h = [int(v) for v in bbox]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    return (H, W), (x0, y0, x1, y1)


def _cheap_silhouette(frame_rgb, bbox, pad=2, k=0.5):
    """Original silhouette: per-crop brightness threshold (mean - k*std)."""
    box = _crop_box(frame_rgb, bbox, pad)
    if box is None:
        return None
    (H, W), (x0, y0, x1, y1) = box
    crop = frame_rgb[y0:y1, x0:x1].astype(np.float32).mean(axis=2)
    thr = crop.mean() - k * crop.std()
    fg = crop < thr
    if not fg.any():
        return None
    mask = np.zeros((H, W), dtype=bool)
    mask[y0:y1, x0:x1] = fg
    return mask


def _clean_silhouette(frame_rgb, bbox, pad=3):
    """Clean silhouette for the bank: Otsu threshold + morphology + largest
    connected component. Drones are dark on bright sky, so OTSU+INV picks the
    dark object; opening kills speckle, closing fills holes, and keeping the
    single largest blob drops disconnected junk. This is the quality lever that
    lets the bank actually match (the cheap mean-k*std mask was the weak link).

    Returns an (H, W) bool mask, or None if cv2 is unavailable or the mask is
    degenerate (so callers can fall back to the cheap method).
    """
    try:
        import cv2
    except Exception:
        return None
    box = _crop_box(frame_rgb, bbox, pad)
    if box is None:
        return None
    (H, W), (x0, y0, x1, y1) = box
    gray = cv2.cvtColor(frame_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    _t, fg = cv2.threshold(gray, 0, 255,
                           cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kern, iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kern, iterations=1)
    n, lbl, stats, _c = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = (lbl == big)
    # Guard: a near-full crop means Otsu latched onto the background (bright
    # object / low contrast) -> unreliable; a few pixels is just speckle.
    if comp.mean() > 0.85 or int(comp.sum()) < 6:
        return None
    mask = np.zeros((H, W), dtype=bool)
    mask[y0:y1, x0:x1] = comp
    return mask


def box_silhouette(frame_rgb, bbox, pad=3, k=0.5):
    """Silhouette for the bank: prefer the clean Otsu+morphology+largest-CC
    mask; fall back to the cheap brightness threshold when cv2 is unavailable or
    the clean mask is degenerate (preserves recall). Returns (H, W) bool or None.
    """
    mask = _clean_silhouette(frame_rgb, bbox, pad)
    if mask is not None:
        return mask
    return _cheap_silhouette(frame_rgb, bbox, pad=2, k=k)


def bank_type(frame_rgb, bbox, bank):
    """Match a detector box to the bank -> (score, verdict, pose) or None."""
    mask = box_silhouette(frame_rgb, bbox)
    if mask is None:
        return None
    return bank.query(mask)


class DroneDetector:
    """COCO-pretrained YOLO wrapper. Lazy import so tests don't need ultralytics."""

    def __init__(self, weights="yolo11n.pt", device=None, imgsz=1280, conf=0.15):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.device, self.imgsz, self.conf = device, imgsz, conf

    def detect(self, frame_rgb):
        r = self.model.predict(frame_rgb, imgsz=self.imgsz, conf=self.conf,
                               verbose=False, device=self.device)[0]
        rows = [(self.model.names[int(b.cls)], float(b.conf),
                 tuple(b.xyxy[0].tolist())) for b in r.boxes]
        return flying_detections(rows, self.conf)
