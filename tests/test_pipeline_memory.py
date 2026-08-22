"""SAM2 runtime memory configuration tests (no checkpoint or network)."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from hdc_det.pipeline import (
    DEFAULT_HF_MODEL,
    build_video_predictor,
    configure_video_predictor_memory,
    resolve_mask_memory,
    video_predictor_config,
)


def _predictor(slot_count=7):
    values = torch.arange(slot_count * 2, dtype=torch.float32).reshape(
        slot_count, 1, 1, 2
    )
    return SimpleNamespace(
        num_maskmem=slot_count,
        maskmem_tpos_enc=torch.nn.Parameter(values.clone()),
    ), values


def test_default_runtime_config_is_1024_three_memory_tail(monkeypatch):
    monkeypatch.delenv("HDC_SAM2_MASK_MEMORY", raising=False)

    assert video_predictor_config() == {
        "model": DEFAULT_HF_MODEL,
        "image_size": 1024,
        "mask_memory": 3,
        "memory_pe_policy": "tail",
    }


def test_mask_memory_env_is_resolved_at_call_time(monkeypatch):
    monkeypatch.setenv("HDC_SAM2_MASK_MEMORY", "7")
    assert video_predictor_config()["mask_memory"] == 7

    monkeypatch.setenv("HDC_SAM2_MASK_MEMORY", "3")
    assert video_predictor_config()["mask_memory"] == 3


@pytest.mark.parametrize("value", ["", "3.5", "many", "0", "-1"])
def test_invalid_mask_memory_is_rejected(value):
    with pytest.raises(ValueError, match="mask memory|HDC_SAM2_MASK_MEMORY"):
        resolve_mask_memory(value)


def test_three_memory_keeps_checkpoint_tail_embeddings():
    predictor, checkpoint_values = _predictor()

    source_indices = configure_video_predictor_memory(predictor, 3)

    assert source_indices == [4, 5, 6]
    assert predictor.num_maskmem == 3
    assert torch.equal(
        predictor.maskmem_tpos_enc.detach(), checkpoint_values[4:7]
    )
    assert predictor.maskmem_tpos_enc.requires_grad is True


def test_native_memory_count_leaves_checkpoint_parameter_untouched():
    predictor, _ = _predictor()
    original = predictor.maskmem_tpos_enc

    assert configure_video_predictor_memory(predictor, 7) == list(range(7))
    assert predictor.num_maskmem == 7
    assert predictor.maskmem_tpos_enc is original


def test_memory_above_checkpoint_capacity_is_rejected_without_mutation():
    predictor, _ = _predictor()
    original = predictor.maskmem_tpos_enc

    with pytest.raises(ValueError, match="exceeds checkpoint capacity 7"):
        configure_video_predictor_memory(predictor, 8)

    assert predictor.num_maskmem == 7
    assert predictor.maskmem_tpos_enc is original


def test_build_configures_memory_after_pretrained_load(monkeypatch):
    predictor, checkpoint_values = _predictor()
    calls = []

    class FakeSAM2VideoPredictor:
        @staticmethod
        def from_pretrained(model, *, device):
            calls.append((model, device, predictor.num_maskmem))
            return predictor

    package = types.ModuleType("sam2")
    package.__path__ = []
    module = types.ModuleType("sam2.sam2_video_predictor")
    module.SAM2VideoPredictor = FakeSAM2VideoPredictor
    monkeypatch.setitem(sys.modules, "sam2", package)
    monkeypatch.setitem(sys.modules, "sam2.sam2_video_predictor", module)

    result = build_video_predictor(
        "mps", hf_model="test/checkpoint", mask_memory=3
    )

    assert result is predictor
    assert calls == [("test/checkpoint", "mps", 7)]
    assert predictor.num_maskmem == 3
    assert torch.equal(
        predictor.maskmem_tpos_enc.detach(), checkpoint_values[4:7]
    )
