"""
scoring.py — Post-hoc scoring of agent predictions vs ground truth.

Why it exists: the agent loop returns AgentTrace objects; scoring converts
these into flat dicts that metrics.py can consume, and produces the
predictions.jsonl file for W&B artifact logging.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Iterator

from src.data.schema import AgentTrace, ScienceQASample
from src.evaluation.metrics import exact_match


def score_trace(trace: AgentTrace, sample: ScienceQASample) -> dict:
    """
    Convert one AgentTrace + ScienceQASample into a flat result dict.
    """
    labels = "ABCDEFGH"
    correct_letter = labels[sample.answer]
    predicted = trace.final_answer or "?"
    is_correct = exact_match(predicted, correct_letter)

    return {
        "sample_id": sample.sample_id,
        "question": sample.question,
        "correct_answer": correct_letter,
        "correct_text": sample.answer_text,
        "predicted": predicted,
        "is_correct": is_correct,
        "num_steps": trace.num_steps,
        "tool_calls": trace.tool_calls,
        "has_image": sample.has_image,
        "subject": sample.subject,
        "grade": sample.grade,
        "category": sample.category,
    }


def write_predictions(results: list[dict], output_path: str) -> None:
    """Write predictions to a JSONL file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")


def load_predictions(path: str) -> list[dict]:
    """Load predictions from a JSONL file."""
    with open(path) as f:
        return [json.loads(line) for line in f]
