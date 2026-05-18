#!/usr/bin/env python3
"""
export_model.py — Merge LoRA adapter into the base model for deployment.

Run this after training to produce a standalone model that can be:
  - loaded with AutoModelForVision2Seq.from_pretrained (no PEFT dependency)
  - pushed to HuggingFace Hub
  - served with vLLM
"""
import argparse
from src.training.checkpoint import merge_and_save
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base_model",    required=True)
    p.add_argument("--adapter_path",  required=True)
    p.add_argument("--output_dir",    required=True)
    p.add_argument("--hf_cache_dir",  default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logger.info("Merging LoRA adapter into base model...")
    merge_and_save(
        base_model_path=args.base_model,
        adapter_path=args.adapter_path,
        output_dir=args.output_dir,
        cache_dir=args.hf_cache_dir,
    )
    logger.info("Merged model saved to %s", args.output_dir)


if __name__ == "__main__":
    main()
