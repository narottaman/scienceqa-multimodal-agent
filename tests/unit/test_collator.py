"""Tests for src/data/collator.py — 5 tests"""
import pytest
import torch
from src.data.collator import MultimodalDataCollator


def _make_feature(seq_len=10, has_image=False):
    f = {
        "input_ids":      torch.zeros(seq_len, dtype=torch.long),
        "attention_mask": torch.ones(seq_len, dtype=torch.long),
        "labels":         torch.full((seq_len,), -100, dtype=torch.long),
    }
    if has_image:
        f["pixel_values"]    = torch.zeros(1, 3, 14, 14)
        f["image_grid_thw"]  = torch.tensor([[1, 14, 14]])
    return f


def test_collator_pads_to_max_len():
    collator = MultimodalDataCollator()
    batch = collator([_make_feature(5), _make_feature(10)])
    assert batch["input_ids"].shape == (2, 10)


def test_collator_labels_padded_with_minus100():
    collator = MultimodalDataCollator()
    batch = collator([_make_feature(4), _make_feature(8)])
    assert (batch["labels"][0][4:] == -100).all()


def test_collator_stacks_pixel_values():
    collator = MultimodalDataCollator()
    batch = collator([_make_feature(5, has_image=True), _make_feature(5, has_image=True)])
    assert batch["pixel_values"].shape[0] == 2


def test_collator_no_image_no_pixel_values():
    collator = MultimodalDataCollator()
    batch = collator([_make_feature(5), _make_feature(5)])
    assert "pixel_values" not in batch


def test_collator_attention_mask_shape():
    collator = MultimodalDataCollator()
    batch = collator([_make_feature(3), _make_feature(6)])
    assert batch["attention_mask"].shape == (2, 6)
