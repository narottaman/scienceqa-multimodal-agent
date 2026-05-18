"""
evaluator.py — Orchestrates model evaluation on the ScienceQA test split.

Why it exists: evaluation has its own loading / batching / decoding logic
that differs from training. Running the evaluator standalone (without the
ReAct agent) gives us a fast direct-decode baseline to compare against.
"""
from __future__ import annotations
import logging
from typing import Optional

import torch
import wandb
from transformers import AutoModelForVision2Seq, AutoProcessor

from src.data.loader import iter_samples
from src.data.preprocessor import ScienceQAPreprocessor
from src.evaluation.metrics import (
    grade_accuracy,
    image_vs_text_accuracy,
    subject_accuracy,
)
from src.evaluation.scoring import score_trace, write_predictions
from src.utils.logging_utils import get_logger
from src.data.schema import AgentTrace

logger = get_logger(__name__)
LABELS = "ABCDEFGH"


class DirectDecodeEvaluator:
    """
    Evaluates a Qwen2-VL model on ScienceQA without the ReAct loop.
    Used as a fast baseline and for sanity-checking SFT quality.
    """

    def __init__(
        self,
        model: AutoModelForVision2Seq,
        processor: AutoProcessor,
        cfg: dict,
        device: str = "cuda",
    ):
        self.model = model
        self.processor = processor
        self.cfg = cfg
        self.device = device
        self.preprocessor = ScienceQAPreprocessor(processor)

    def evaluate(
        self,
        split: str = "test",
        hf_cache_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
        max_samples: Optional[int] = None,
    ) -> dict:
        """
        Run evaluation and return a metrics dict.
        Also writes predictions.jsonl and logs to W&B.
        """
        results = []
        for sample in iter_samples(split, hf_cache_dir=hf_cache_dir, max_samples=max_samples):
            predicted = self._predict_one(sample)
            # Wrap as a minimal AgentTrace for scoring
            labels = LABELS
            correct_letter = labels[sample.answer]
            trace = AgentTrace(
                sample_id=sample.sample_id,
                question=sample.question,
                final_answer=predicted,
                correct_answer=sample.answer_text,
                is_correct=(predicted.upper() == correct_letter.upper()),
                num_steps=1,
                tool_calls=0,
            )
            results.append(score_trace(trace, sample))

        metrics = self._aggregate(results)
        if output_dir:
            pred_path = f"{output_dir}/predictions.jsonl"
            write_predictions(results, pred_path)
            logger.info("Predictions saved to %s", pred_path)
        if wandb.run:
            wandb.log(metrics)
        return metrics

    def _predict_one(self, sample) -> str:
        from src.agent.prompt_templates import build_react_prompt
        from src.agent.parser import extract_answer_letter

        messages = build_react_prompt(sample)
        # Swap system prompt to direct answer mode
        messages[0]["content"] = (
            "You are a scientific reasoning assistant. "
            "Output only the letter of the correct answer. Format: (X)"
        )
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images = [sample.image] if sample.has_image else None
        inputs = self.processor(
            text=[text], images=images, return_tensors="pt"
        ).to(self.device)

        with torch.inference_mode():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.cfg.get("max_new_tokens", 32),
                do_sample=False,
            )
        new_tokens = out_ids[:, inputs["input_ids"].shape[1]:]
        raw = self.processor.decode(new_tokens[0], skip_special_tokens=True)
        return extract_answer_letter(raw) or "?"

    def _aggregate(self, results: list[dict]) -> dict:
        n = len(results)
        correct = sum(r["is_correct"] for r in results)
        metrics = {"exact_match": correct / max(n, 1), "n_samples": n}
        metrics.update(subject_accuracy(results))
        metrics.update(grade_accuracy(results))
        metrics.update(image_vs_text_accuracy(results))
        return metrics
