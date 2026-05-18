"""
checkpoint.py — Helpers for saving, loading, and merging LoRA checkpoints.

Why it exists: merging LoRA weights back into the base model for deployment
requires specific PEFT calls. Centralising that here prevents mistakes in scripts.
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional

import torch
from peft import PeftModel
from transformers import AutoModelForVision2Seq, AutoProcessor

logger = logging.getLogger(__name__)


def save_adapter(model: PeftModel, output_dir: str) -> None:
    """Save only the LoRA adapter weights (small, ~200MB)."""
    model.save_pretrained(output_dir)
    logger.info("LoRA adapter saved to %s", output_dir)


def load_adapter(
    base_model_path: str,
    adapter_path: str,
    device_map: str = "auto",
    torch_dtype: torch.dtype = torch.bfloat16,
    cache_dir: Optional[str] = None,
) -> PeftModel:
    """Load base model + apply LoRA adapter."""
    base = AutoModelForVision2Seq.from_pretrained(
        base_model_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
        cache_dir=cache_dir,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    logger.info("Loaded adapter from %s onto %s", adapter_path, base_model_path)
    return model


def merge_and_save(
    base_model_path: str,
    adapter_path: str,
    output_dir: str,
    cache_dir: Optional[str] = None,
) -> None:
    """
    Merge LoRA weights into the base model and save the full model.
    Use this before vLLM serving or shipping to HuggingFace Hub.
    """
    logger.info("Merging LoRA adapter into base model...")
    model = load_adapter(base_model_path, adapter_path, cache_dir=cache_dir)
    merged = model.merge_and_unload()
    merged.save_pretrained(output_dir)
    # Also save the processor/tokenizer
    proc = AutoProcessor.from_pretrained(base_model_path, cache_dir=cache_dir)
    proc.save_pretrained(output_dir)
    logger.info("Merged model saved to %s", output_dir)
