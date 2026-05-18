#!/usr/bin/env python3
"""
train_sft.py — Entry point for Supervised Fine-Tuning on ScienceQA.

Runs as SLURM job slurm_01_train.sh (requires 1x A100 80GB).
Loads pre-processed datasets from disk (output of load_data.py),
builds the SFT trainer, and runs training with LoRA + W&B logging.
"""
import argparse
import logging
import os
from pathlib import Path

import torch
import wandb
import yaml
from datasets import load_from_disk
from transformers import AutoProcessor, set_seed

from src.data.preprocessor import ScienceQAPreprocessor
from src.training.sft_trainer import ScienceQASFTTrainer
from src.utils.device_utils import gpu_memory_gb, log_gpu_memory
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_config", required=True)
    p.add_argument("--sft_config",   required=True)
    p.add_argument("--data_dir",     required=True)
    p.add_argument("--output_dir",   required=True)
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_eval_samples",  type=int, default=None)
    return p.parse_args()


def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()
    model_cfg = load_yaml(args.model_config)
    sft_cfg   = load_yaml(args.sft_config)

    set_seed(sft_cfg.get("seed", 42))
    logger.info("GPU memory available: %.1f GB", gpu_memory_gb())

    # ── W&B ──────────────────────────────────────────────────────────────────
    wandb.init(
        project=sft_cfg.get("wandb_project", "scienceqa-multimodal-agent"),
        name=sft_cfg.get("run_name", "scienceqa-sft"),
        config={**model_cfg, **sft_cfg},
    )

    # ── Load preprocessed datasets from disk ──────────────────────────────────
    logger.info("Loading datasets from %s", args.data_dir)
    raw_train = load_from_disk(str(Path(args.data_dir) / "train"))
    raw_eval  = load_from_disk(str(Path(args.data_dir) / "validation"))

    if args.max_train_samples:
        raw_train = raw_train.select(range(min(args.max_train_samples, len(raw_train))))
    if args.max_eval_samples:
        raw_eval = raw_eval.select(range(min(args.max_eval_samples, len(raw_eval))))

    logger.info("Train: %d | Eval: %d", len(raw_train), len(raw_eval))

    # ── Preprocess: convert HF Dataset rows → model input dicts ──────────────
    processor = AutoProcessor.from_pretrained(
        model_cfg["model_name_or_path"],
        cache_dir=model_cfg.get("hf_cache_dir"),
        trust_remote_code=True,
    )
    preprocessor = ScienceQAPreprocessor(
        processor,
        max_seq_length=sft_cfg.get("max_seq_length", 2048),
        max_pixels=sft_cfg.get("max_pixels", 1_003_520),
        min_pixels=sft_cfg.get("min_pixels", 3_136),
    )

    def preprocess_fn(row):
        from src.data.loader import _row_to_sample
        sample = _row_to_sample(0, row)
        return preprocessor.encode(sample, add_labels=True)

    logger.info("Preprocessing train split...")
    train_ds = raw_train.map(preprocess_fn, remove_columns=raw_train.column_names, num_proc=4)
    logger.info("Preprocessing eval split...")
    eval_ds  = raw_eval.map(preprocess_fn, remove_columns=raw_eval.column_names, num_proc=4)

    # ── Train ─────────────────────────────────────────────────────────────────
    trainer = ScienceQASFTTrainer(
        model_cfg=model_cfg,
        sft_cfg=sft_cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        output_dir=args.output_dir,
        processor=processor,
    )
    log_gpu_memory(logger)
    trainer.train()
    wandb.finish()
    logger.info("SFT training complete.")


if __name__ == "__main__":
    main()
