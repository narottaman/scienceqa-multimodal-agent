"""Tests for src/training/lora_config.py — 4 tests"""
import pytest
from peft import LoraConfig, TaskType
from src.training.lora_config import build_lora_config


def test_lora_config_returns_loraconfig():
    cfg = build_lora_config()
    assert isinstance(cfg, LoraConfig)


def test_lora_config_task_type():
    cfg = build_lora_config()
    assert cfg.task_type == TaskType.CAUSAL_LM


def test_lora_config_target_modules():
    cfg = build_lora_config()
    assert "q_proj" in cfg.target_modules
    assert "v_proj" in cfg.target_modules


def test_lora_config_custom_r():
    cfg = build_lora_config(r=32, lora_alpha=64)
    assert cfg.r == 32
    assert cfg.lora_alpha == 64
