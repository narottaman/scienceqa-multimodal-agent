"""Tests for src/training/sft_trainer.py — 3 tests (build_training_args only)"""
import pytest
from src.training.sft_trainer import build_training_args


def test_build_training_args_basic():
    args = build_training_args({"num_train_epochs": 2, "learning_rate": 1e-4}, "/tmp/out")
    assert args.num_train_epochs == 2
    assert args.learning_rate == pytest.approx(1e-4)


def test_build_training_args_defaults():
    args = build_training_args({}, "/tmp/out")
    assert args.seed == 42
    assert args.bf16 is True


def test_build_training_args_output_dir():
    args = build_training_args({}, "/my/output")
    assert args.output_dir == "/my/output"
