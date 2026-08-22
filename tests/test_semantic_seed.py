import numpy as np
import pytest
import torch

from hdc_det import semantic_seed


class _FakeModel:
    def __init__(self):
        self.moves = []

    def __call__(self, **_inputs):
        return object()

    def to(self, device):
        self.moves.append(str(device))
        return self


class _FakeProcessor:
    def __call__(self, **_kwargs):
        return {"pixel_values": torch.zeros((1, 1))}

    def post_process_grounded_object_detection(self, *_args, **_kwargs):
        return [{
            "boxes": torch.tensor([
                [-4.0, -3.0, 104.0, 53.0],
                [0.0, 0.0, 100.0, 50.0],
                [10.0, 10.0, 20.0, 20.0],
                [30.0, 30.0, 30.0, 40.0],
            ]),
            "scores": torch.tensor([0.90, 0.80, 0.70, 0.60]),
            "text_labels": ["tank", "main battle tank", "tank", "tank"],
        }]


def test_tank_seed_clamps_deduplicates_and_records_pinned_model(monkeypatch):
    model = _FakeModel()
    monkeypatch.setattr(
        semantic_seed, "_load_model", lambda _device: (_FakeProcessor(), model)
    )
    image = np.zeros((50, 100, 3), dtype=np.uint8)

    candidates = semantic_seed.propose_tank_seed([(7, image)], device="cpu")

    assert [candidate["box"] for candidate in candidates] == [
        [0.0, 0.0, 100.0, 50.0],
        [10.0, 10.0, 20.0, 20.0],
    ]
    assert candidates[0]["confidence"] == pytest.approx(0.90)
    assert candidates[0]["revision"] == semantic_seed.OWLV2_MODEL_REVISION
    assert candidates[0]["threshold"] == 0.50
    assert model.moves[-1] == "cpu"


def test_tank_seed_abstains_without_frames_and_validates_threshold():
    assert semantic_seed.propose_tank_seed([], device="cpu") == []
    with pytest.raises(ValueError, match="between 0 and 1"):
        semantic_seed.propose_tank_seed(
            [(0, np.zeros((4, 4, 3), dtype=np.uint8))],
            device="cpu",
            threshold=1.1,
        )
