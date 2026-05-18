"""wandb_utils.py — W&B initialisation and artifact logging helpers."""
from __future__ import annotations
import os
from pathlib import Path
from typing import Optional
import wandb


def init_wandb(
    project: str,
    run_name: Optional[str] = None,
    config: Optional[dict] = None,
    tags: Optional[list[str]] = None,
) -> wandb.run:
    return wandb.init(
        project=project,
        name=run_name,
        config=config or {},
        tags=tags or [],
        resume="allow",
    )


def log_predictions_artifact(predictions_path: str, run: Optional[wandb.run] = None) -> None:
    """Upload predictions.jsonl as a W&B artifact."""
    r = run or wandb.run
    if r is None:
        return
    artifact = wandb.Artifact("predictions", type="dataset")
    artifact.add_file(predictions_path)
    r.log_artifact(artifact)


def log_eval_table(results: list[dict], run: Optional[wandb.run] = None) -> None:
    """Upload evaluation results as a W&B Table."""
    r = run or wandb.run
    if r is None or not results:
        return
    columns = list(results[0].keys())
    rows = [[row[c] for c in columns] for row in results]
    table = wandb.Table(columns=columns, data=rows)
    r.log({"eval/predictions_table": table})
