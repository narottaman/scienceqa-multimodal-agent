"""Tests for src/training/checkpoint.py — 3 tests (mocked model calls)"""
import pytest
from unittest.mock import patch, MagicMock
from src.training.checkpoint import save_adapter, merge_and_save


def test_save_adapter_calls_save_pretrained():
    mock_model = MagicMock()
    save_adapter(mock_model, "/tmp/fake_adapter")
    mock_model.save_pretrained.assert_called_once_with("/tmp/fake_adapter")


def test_load_adapter_importable():
    from src.training.checkpoint import load_adapter
    assert callable(load_adapter)


def test_merge_and_save_calls_save(tmp_path):
    mock_model = MagicMock()
    mock_merged = MagicMock()
    mock_model.merge_and_unload.return_value = mock_merged
    mock_proc = MagicMock()

    with patch("src.training.checkpoint.load_adapter", return_value=mock_model), \
         patch("src.training.checkpoint.AutoProcessor.from_pretrained", return_value=mock_proc):
        merge_and_save("base_path", "adapter_path", str(tmp_path))

    mock_merged.save_pretrained.assert_called_once()
    mock_proc.save_pretrained.assert_called_once()
