"""device_utils.py — CUDA / device selection helpers."""
from __future__ import annotations
import torch


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def gpu_memory_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / 1e9


def log_gpu_memory(logger=None) -> None:
    if not torch.cuda.is_available():
        return
    allocated = torch.cuda.memory_allocated() / 1e9
    reserved  = torch.cuda.memory_reserved() / 1e9
    msg = f"GPU memory: {allocated:.2f} GB allocated / {reserved:.2f} GB reserved"
    if logger:
        logger.info(msg)
    else:
        print(msg)
