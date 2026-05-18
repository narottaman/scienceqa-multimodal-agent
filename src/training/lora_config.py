"""
lora_config.py — Build LoRA / PEFT config for Qwen2-VL-7B.

Why it exists: LoRA target module names are model-specific.
Qwen2-VL has both a language backbone and a vision encoder.
We apply LoRA only to the language backbone (cost-effective and
sufficient for SFT on ScienceQA).
"""
from __future__ import annotations
from peft import LoraConfig, TaskType


def build_lora_config(
    r: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.05,
    bias: str = "none",
) -> LoraConfig:
    """
    Build a LoraConfig for Qwen2-VL-7B-Instruct language layers.

    The target modules are the QKV projections + MLP gates in the
    transformer blocks (not the ViT vision encoder — we freeze that).
    """
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias=bias,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        # Qwen2-VL has vision_tower; freeze it and only train language modules
        modules_to_save=None,
    )
