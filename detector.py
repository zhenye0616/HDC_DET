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


def box_silhouette(frame_rgb, bbox, pad=2, k=0.5):
    """Cheap silhouette for the bank: dark-on-bright foreground inside the box.

    Drones are dark against bright sky, so a per-crop brightness threshold gives
    a usable mask without SAM. Returns an (H, W) bool mask, or None if empty.
    """
    H, W = frame_rgb.shape[:2]
    x, y, w, h = [int(v) for v in bbox]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    crop = frame_rgb[y0:y1, x0:x1].astype(np.float32).mean(axis=2)
    thr = crop.mean() - k * crop.std()
    fg = crop < thr
    if not fg.any():
        return None
    mask = np.zeros((H, W), dtype=bool)
    mask[y0:y1, x0:x1] = fg
    return mask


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
