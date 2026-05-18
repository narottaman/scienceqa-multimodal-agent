"""
sft_trainer.py — Builds and runs HuggingFace Trainer for SFT on ScienceQA.

Why it exists: wiring the model, LoRA, dataset, collator, and callbacks
requires ~100 lines of boilerplate; isolating it here keeps train_sft.py
as a thin CLI and makes the trainer independently testable.
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional

import torch
from datasets import Dataset as HFDataset
from peft import get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForVision2Seq,
    AutoProcessor,
    Trainer,
    TrainingArguments,
)

from src.data.collator import MultimodalDataCollator
from src.evaluation.metrics import compute_exact_match_metric
from src.training.callbacks import CheckpointCleanupCallback, WandbMetricsCallback
from src.training.lora_config import build_lora_config
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def build_training_args(cfg: dict, output_dir: str) -> TrainingArguments:
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=cfg.get("num_train_epochs", 3),
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 2),
        per_device_eval_batch_size=cfg.get("per_device_eval_batch_size", 2),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 8),
        learning_rate=float(cfg.get("learning_rate", 2e-4)),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=cfg.get("warmup_ratio", 0.05),
        weight_decay=cfg.get("weight_decay", 0.01),
        max_grad_norm=cfg.get("max_grad_norm", 1.0),
        optim=cfg.get("optim", "adamw_torch_fused"),
        eval_strategy=cfg.get("eval_strategy", "steps"),
        eval_steps=cfg.get("eval_steps", 200),
        save_strategy=cfg.get("save_strategy", "steps"),
        save_steps=cfg.get("save_steps", 200),
        save_total_limit=cfg.get("save_total_limit", 3),
        load_best_model_at_end=cfg.get("load_best_model_at_end", True),
        metric_for_best_model=cfg.get("metric_for_best_model", "eval_exact_match"),
        greater_is_better=cfg.get("greater_is_better", True),
        logging_steps=cfg.get("logging_steps", 10),
        report_to=cfg.get("report_to", "wandb"),
        run_name=cfg.get("run_name", "scienceqa-sft"),
        bf16=cfg.get("bf16", True),
        tf32=cfg.get("tf32", True),
        dataloader_num_workers=cfg.get("dataloader_num_workers", 4),
        remove_unused_columns=False,
        seed=cfg.get("seed", 42),
    )


class ScienceQASFTTrainer:
    """
    Wraps HuggingFace Trainer for multimodal SFT on ScienceQA with Qwen2-VL + LoRA.
    """

    def __init__(
        self,
        model_cfg: dict,
        sft_cfg: dict,
        train_dataset: HFDataset,
        eval_dataset: HFDataset,
        output_dir: str,
        processor: Optional[AutoProcessor] = None,
    ):
        self.model_cfg = model_cfg
        self.sft_cfg = sft_cfg
        self.output_dir = output_dir

        logger.info("Loading model: %s", model_cfg["model_name_or_path"])
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_cfg["model_name_or_path"],
            torch_dtype=torch.bfloat16,
            device_map="auto",
            cache_dir=model_cfg.get("hf_cache_dir"),
            trust_remote_code=True,
            attn_implementation=model_cfg.get("attn_implementation", "flash_attention_2"),
        )
        self.processor = processor or AutoProcessor.from_pretrained(
            model_cfg["model_name_or_path"],
            cache_dir=model_cfg.get("hf_cache_dir"),
            trust_remote_code=True,
        )

        # Apply LoRA
        lora_cfg = build_lora_config(
            r=sft_cfg.get("lora_r", 64),
            lora_alpha=sft_cfg.get("lora_alpha", 128),
            lora_dropout=sft_cfg.get("lora_dropout", 0.05),
        )
        self.model = get_peft_model(self.model, lora_cfg)
        self.model.print_trainable_parameters()

        self.collator = MultimodalDataCollator(
            pad_token_id=self.processor.tokenizer.pad_token_id or 0,
        )
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset

    def train(self) -> None:
        training_args = build_training_args(self.sft_cfg, self.output_dir)

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            data_collator=self.collator,
            compute_metrics=compute_exact_match_metric,
            callbacks=[WandbMetricsCallback(), CheckpointCleanupCallback()],
        )
        trainer.train()
        logger.info("Training complete. Best model at: %s", trainer.state.best_model_checkpoint)
