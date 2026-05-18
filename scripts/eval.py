#!/usr/bin/env python3
"""
eval.py — Direct-decode evaluation of the fine-tuned model on ScienceQA test split.

Runs as SLURM job slurm_03_eval.sh (1x A100 80GB).
This is a faster evaluation than running the full ReAct agent: the model
outputs the answer letter directly (greedy decoding, no tool calls).
Use this to benchmark SFT quality before running the agent.
"""
import argparse
from pathlib import Path

import torch
import wandb
import yaml
from transformers import AutoProcessor

from src.evaluation.evaluator import DirectDecodeEvaluator
from src.training.checkpoint import load_adapter
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_config",  required=True)
    p.add_argument("--eval_config",   required=True)
    p.add_argument("--adapter_path",  required=True)
    p.add_argument("--data_dir",      required=True)
    p.add_argument("--output_dir",    required=True)
    p.add_argument("--max_samples",   type=int, default=None)
    return p.parse_args()


def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()
    model_cfg = load_yaml(args.model_config)
    eval_cfg  = load_yaml(args.eval_config)

    wandb.init(
        project=eval_cfg.get("wandb_project", "scienceqa-multimodal-agent"),
        name=eval_cfg.get("run_name", "scienceqa-eval"),
        config={**model_cfg, **eval_cfg},
    )

    logger.info("Loading model from %s", args.adapter_path)
    model = load_adapter(
        base_model_path=model_cfg["model_name_or_path"],
        adapter_path=args.adapter_path,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        cache_dir=model_cfg.get("hf_cache_dir"),
    )
    processor = AutoProcessor.from_pretrained(
        model_cfg["model_name_or_path"],
        cache_dir=model_cfg.get("hf_cache_dir"),
        trust_remote_code=True,
    )

    evaluator = DirectDecodeEvaluator(model, processor, eval_cfg)
    metrics = evaluator.evaluate(
        split=eval_cfg.get("split", "test"),
        hf_cache_dir=model_cfg.get("hf_cache_dir"),
        output_dir=args.output_dir,
        max_samples=args.max_samples,
    )

    import json
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    report_path = f"{args.output_dir}/eval_report.json"
    with open(report_path, "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Evaluation complete. Metrics:")
    for k, v in metrics.items():
        logger.info("  %s: %s", k, v)

    wandb.finish()


if __name__ == "__main__":
    main()
