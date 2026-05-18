"""Tests for src/utils/wandb_utils.py — 2 tests (no live W&B calls)"""
import pytest
from unittest.mock import patch, MagicMock
from src.utils.wandb_utils import log_predictions_artifact, log_eval_table


def test_log_predictions_artifact_no_run():
    # Should not raise when wandb.run is None
    with patch("src.utils.wandb_utils.wandb.run", None):
        log_predictions_artifact("/tmp/fake.jsonl", run=None)


def test_log_eval_table_empty():
    with patch("src.utils.wandb_utils.wandb.run", MagicMock()):
        # Empty results: should not raise
        log_eval_table([], run=None)
