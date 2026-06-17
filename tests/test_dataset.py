import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest
from dataset import parse_labels

DEFAULT_SAM = {"pred_iou": 0.88, "stability": 0.92}


def test_parse_labels_uses_default_sam_and_normalizes_regions():
    entries = [{"file": "a.png",
                "regions": [{"bbox": [1, 2, 3, 4], "label": "target",
                             "airframe": "shahed-136"},
                            {"bbox": [5, 6, 7, 8], "label": "distractor"}]}]
    out = parse_labels(entries, DEFAULT_SAM)
    assert len(out) == 1
    fname, regions, sam = out[0]
    assert fname == "a.png" and sam == DEFAULT_SAM
    assert regions[0] == {"bbox": (1, 2, 3, 4), "label": "target",
                          "airframe": "shahed-136"}
    assert regions[1] == {"bbox": (5, 6, 7, 8), "label": "distractor"}


def test_parse_labels_per_file_sam_overrides_default():
    entries = [{"file": "a.png", "sam": {"pred_iou": 0.7, "stability": 0.85},
                "regions": [{"bbox": [0, 0, 1, 1], "label": "target"}]}]
    _, _, sam = parse_labels(entries, DEFAULT_SAM)[0]
    assert sam == {"pred_iou": 0.7, "stability": 0.85}


def test_parse_labels_rejects_bad_label_and_bbox():
    bad = [
        {"bbox": [0, 0, 1, 1], "label": "bird"},      # bad label
        {"bbox": [0, 0, 1], "label": "target"},        # wrong length
        {"bbox": [0, 0, 0, 5], "label": "target"},     # zero width
        {"bbox": [0, 0, 5, -3], "label": "target"},    # negative height
        {"bbox": [0, 0, "5", 5], "label": "target"},   # non-numeric
    ]
    for region in bad:
        with pytest.raises(ValueError):
            parse_labels([{"file": "a.png", "regions": [region]}], DEFAULT_SAM)
