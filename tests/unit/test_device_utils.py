"""Tests for src/utils/device_utils.py — 3 tests"""
import pytest
from src.utils.device_utils import get_device, gpu_memory_gb, safe_divide


def test_get_device_returns_string():
    d = get_device()
    assert d in ("cuda", "cpu")


def test_gpu_memory_nonnegative():
    mem = gpu_memory_gb()
    assert mem >= 0.0


# Re-import safe_divide from math_utils to avoid duplication
def test_device_module_importable():
    from src.utils import device_utils
    assert hasattr(device_utils, "get_device")
