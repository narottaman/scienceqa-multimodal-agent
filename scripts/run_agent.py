#!/usr/bin/env python3
"""
run_agent.py — Run the multimodal ReAct agent on a ScienceQA split.

Runs as SLURM job slurm_02_run_agent.sh (requires 1x A100 80GB).
Loads the fine-tuned model + LoRA adapter, constructs the tool registry,
and iterates over the dataset, producing an AgentTrace per example.
Outputs are saved as predictions.jsonl and logged to W&B.
"""
import argparse
import logging
from pathlib import Path

import torch
import wandb
import yaml
from transformers import AutoModelForVision2Seq, AutoProcessor

from src.agent.loop import AgentConfig, MultimodalReActAgent
from src.agent.tools import Calculator, CodeExecutor, ImageAnalyzer, ToolRegistry
from src.data.loader import iter_samples
from src.evaluation.scoring import score_trace, write_predictions
from src.training.checkpoint import load_adapter
from src.utils.logging_utils import get_logger
from src.utils.wandb_utils import log_eval_table, log_predictions_artifact

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_config",  required=True)
    p.add_argument("--agent_config",  required=True)
    p.add_argument("--adapter_path",  required=True, help="Path to LoRA adapter checkpoint")
    p.add_argument("--data_dir",      required=True)
    p.add_argument("--split",         default="test")
    p.add_argument("--output_dir",    required=True)
    p.add_argument("--max_samples",   type=int, default=None)
    return p.parse_args()


def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()
    model_cfg = load_yaml(args.model_config)
    agent_cfg  = load_yaml(args.agent_config)

    wandb.init(
        project=agent_cfg.get("wandb_project", "scienceqa-multimodal-agent"),
        name=agent_cfg.get("run_name", "scienceqa-agent-run"),
        config={**model_cfg, **agent_cfg},
    )

    # ── Load model + adapter ──────────────────────────────────────────────────
    logger.info("Loading model + LoRA adapter from %s", args.adapter_path)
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

    # ── Build tools ───────────────────────────────────────────────────────────
    tools_cfg = agent_cfg.get("tools", {})
    tools = []
    if tools_cfg.get("image_analyzer", {}).get("enabled", True):
        tools.append(ImageAnalyzer(
            model=model,
            processor=processor,
            max_new_tokens=tools_cfg["image_analyzer"].get("max_new_tokens", 256),
        ))
    if tools_cfg.get("calculator", {}).get("enabled", True):
        tools.append(Calculator(timeout_seconds=tools_cfg.get("calculator", {}).get("timeout_seconds", 5)))
    if tools_cfg.get("code_executor", {}).get("enabled", True):
        tools.append(CodeExecutor(timeout_seconds=tools_cfg.get("code_executor", {}).get("timeout_seconds", 10)))

    registry = ToolRegistry(tools)
    logger.info("Tool registry: %s", registry.tool_names)

    # ── Build agent ───────────────────────────────────────────────────────────
    config = AgentConfig(
        max_steps=agent_cfg.get("max_steps", 8),
        max_new_tokens_per_step=agent_cfg.get("max_new_tokens_per_step", 256),
        temperature=agent_cfg.get("temperature", 0.1),
        do_sample=agent_cfg.get("do_sample", True),
    )
    agent = MultimodalReActAgent(model, processor, registry, config)

    # ── Run ───────────────────────────────────────────────────────────────────
    results = []
    for sample in iter_samples(args.split, hf_cache_dir=model_cfg.get("hf_cache_dir"), max_samples=args.max_samples):
        trace = agent.run(sample)
        result = score_trace(trace, sample)
        results.append(result)
        if len(results) % 100 == 0:
            acc = sum(r["is_correct"] for r in results) / len(results)
            logger.info("Processed %d | running accuracy: %.4f", len(results), acc)
            wandb.log({"running_accuracy": acc, "n_processed": len(results)})

    # ── Save results ──────────────────────────────────────────────────────────
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    pred_path = f"{args.output_dir}/predictions.jsonl"
    write_predictions(results, pred_path)
    log_predictions_artifact(pred_path)
    log_eval_table(results[:200])   # log first 200 rows as W&B table

    acc = sum(r["is_correct"] for r in results) / max(len(results), 1)
    logger.info("Final accuracy: %.4f (%d / %d)", acc, sum(r["is_correct"] for r in results), len(results))
    wandb.log({"final_accuracy": acc})
    wandb.finish()


if __name__ == "__main__":
    main()
