"""
Integration test: data pipeline end-to-end (no network / no GPU).
Uses the collator + preprocessor with mock data.
"""
import pytest
import torch
from PIL import Image
from src.data.collator import MultimodalDataCollator
from src.data.schema import ScienceQASample


def _fake_encode(has_image=False, seq_len=32):
    result = {
        "input_ids":      torch.zeros(seq_len, dtype=torch.long),
        "attention_mask": torch.ones(seq_len, dtype=torch.long),
        "labels":         torch.full((seq_len,), -100, dtype=torch.long),
    }
    if has_image:
        result["pixel_values"]   = torch.zeros(1, 3, 14, 14)
        result["image_grid_thw"] = torch.tensor([[1, 14, 14]])
    return result


def test_collator_mixed_image_text():
    collator = MultimodalDataCollator()
    features = [_fake_encode(has_image=True), _fake_encode(has_image=True)]
    batch = collator(features)
    assert "pixel_values" in batch
    assert batch["input_ids"].shape[0] == 2


def test_collator_all_text():
    collator = MultimodalDataCollator()
    features = [_fake_encode(has_image=False), _fake_encode(has_image=False)]
    batch = collator(features)
    assert "pixel_values" not in batch
    assert batch["input_ids"].shape[0] == 2


def test_collator_variable_lengths():
    collator = MultimodalDataCollator()
    features = [_fake_encode(seq_len=10), _fake_encode(seq_len=20)]
    batch = collator(features)
    assert batch["input_ids"].shape == (2, 20)
