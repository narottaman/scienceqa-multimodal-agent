"""Integration test: SFT trainer args building (no actual training)."""
import pytest
from src.training.sft_trainer import build_training_args


def test_training_args_gradient_accumulation():
    cfg = {"gradient_accumulation_steps": 4, "per_device_train_batch_size": 2}
    args = build_training_args(cfg, "/tmp/out")
    assert args.gradient_accumulation_steps == 4
    assert args.per_device_train_batch_size == 2


def test_training_args_bf16():
    args = build_training_args({}, "/tmp/out")
    assert args.bf16 is True


def test_training_args_wandb_report():
    args = build_training_args({"report_to": "wandb"}, "/tmp/out")
    assert args.report_to == "wandb"
