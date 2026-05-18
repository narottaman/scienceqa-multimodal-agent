"""Tests for src/training/callbacks.py — 3 tests"""
import pytest
from unittest.mock import MagicMock, patch
from src.training.callbacks import WandbMetricsCallback, CheckpointCleanupCallback


def test_wandb_callback_logs_on_evaluate():
    cb = WandbMetricsCallback()
    mock_run = MagicMock()
    with patch("src.training.callbacks.wandb.run", mock_run):
        cb.on_evaluate(
            args=MagicMock(), state=MagicMock(global_step=100),
            control=MagicMock(),
            metrics={"eval_loss": 1.5, "eval_exact_match": 0.75},
        )
        mock_run.log.assert_called_once()


def test_checkpoint_callback_logs_on_save(caplog):
    cb = CheckpointCleanupCallback()
    import logging
    with caplog.at_level(logging.INFO):
        cb.on_save(
            args=MagicMock(),
            state=MagicMock(global_step=200, best_metric=0.82),
            control=MagicMock(),
        )
    assert "200" in caplog.text


def test_wandb_callback_no_run():
    cb = WandbMetricsCallback()
    with patch("src.training.callbacks.wandb.run", None):
        # Should not raise
        cb.on_evaluate(
            args=MagicMock(), state=MagicMock(global_step=0),
            control=MagicMock(), metrics={"eval_loss": 1.0},
        )
