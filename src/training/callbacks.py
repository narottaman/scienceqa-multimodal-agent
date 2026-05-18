"""
callbacks.py — HuggingFace Trainer callbacks for logging and checkpointing.

Why it exists: W&B logging of per-subject accuracy during eval requires
a custom callback because the Trainer only logs aggregate metrics.
"""
from __future__ import annotations
import logging
from transformers import TrainerCallback, TrainerState, TrainerControl, TrainingArguments
import wandb

logger = logging.getLogger(__name__)


class WandbMetricsCallback(TrainerCallback):
    """
    Log additional eval metrics (per-subject, per-grade accuracy) to W&B.
    These are computed externally and passed via `trainer.state.log_history`.
    """

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict,
        **kwargs,
    ) -> None:
        if not wandb.run:
            return
        # Log everything with a consistent prefix
        wandb_metrics = {
            f"eval/{k}": v
            for k, v in metrics.items()
            if isinstance(v, (int, float))
        }
        wandb.log(wandb_metrics, step=state.global_step)
        logger.info("Logged %d eval metrics to W&B.", len(wandb_metrics))


class CheckpointCleanupCallback(TrainerCallback):
    """
    Keep only the N best checkpoints based on eval_exact_match.
    The Trainer's save_total_limit handles this natively, but this
    callback adds explicit logging for auditing.
    """

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> None:
        logger.info(
            "Checkpoint saved at step %d | best metric so far: %s",
            state.global_step,
            state.best_metric,
        )
