import numpy as np

from pipeline import sam_segments


HIRES = np.zeros((40, 40), dtype=bool)
HIRES[8:32, 8:32] = True
SEG = np.zeros((20, 20), dtype=bool)
SEG[4:12, 4:12] = True  # area 64: passes MIN_AREA=40 and MAX_FRAC gate


class FakeGen:
    def generate_from_rois(self, frame, rois):
        return [{"segmentation": SEG, "segmentation_hires": HIRES,
                 "bbox": [4, 4, 8, 8], "area": 64}]


class FakeBank:
    def __init__(self):
        self.seen = []

    def topk(self, mask, k=12):
        self.seen.append(mask)
        return [{"score": 0.8, "verdict": "MATCH_STRICT",
                 "pose": (0.0, 0.0, 0.0), "index": 0}]


class FakeMatcher:
    def __init__(self):
        self.seen = []

    def match(self, mask, candidates):
        self.seen.append(mask)
        return {"point_score": 0.1, "point_distance": 2.0,
                "pose": [0.0, 0.0, 0.0], "bank_index": 0}


def test_bank_and_point_matcher_receive_hires_silhouette_when_present():
    bank = FakeBank()
    matcher = FakeMatcher()
    frame = np.zeros((20, 20, 3), dtype=np.uint8)

    records = sam_segments(FakeGen(), bank, frame, rois=[(1, 1, 4, 4)],
                           point_matcher=matcher)

    assert len(records) == 1
    assert bank.seen[0] is HIRES
    assert matcher.seen[0] is HIRES
    # spatial fields still come from the frame-space mask
    assert records[0]["bbox"] == [4, 4, 8, 8]
