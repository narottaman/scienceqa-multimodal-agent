"""
metrics.py — Metric computation functions for ScienceQA evaluation.

Why it exists: keeping metric logic separate from the evaluator
means metrics can be tested in isolation and reused in the Trainer's
compute_metrics callback.
"""
from __future__ import annotations
from collections import defaultdict
from typing import Optional

import numpy as np


def exact_match(predicted: str, correct: str) -> bool:
    """
    Case-insensitive exact match of single letter answers.
    Strips parentheses and whitespace before comparing.
    """
    p = predicted.strip().strip("()").upper()
    c = correct.strip().strip("()").upper()
    return p == c


def compute_exact_match_metric(eval_pred) -> dict[str, float]:
    """
    HuggingFace Trainer-compatible compute_metrics callback.
    eval_pred is a namedtuple with .predictions and .label_ids.
    """
    # predictions are logits (B, seq, vocab); take argmax over last two dims
    predictions, labels = eval_pred
    # Simplify: treat predictions as pre-decoded strings if possible,
    # else fall back to argmax
    if isinstance(predictions, np.ndarray) and predictions.ndim == 3:
        pred_ids = np.argmax(predictions, axis=-1)
    else:
        pred_ids = predictions

    # Count exact matches (placeholder — actual decoding happens in evaluator.py)
    n = len(pred_ids)
    correct = int(np.sum(pred_ids == labels))
    return {"exact_match": correct / max(n, 1)}


def subject_accuracy(results: list[dict]) -> dict[str, float]:
    """
    Compute per-subject accuracy from a list of result dicts.

    Each dict must have keys: 'subject', 'is_correct'.
    Returns {subject: accuracy_float}.
    """
    subject_hits: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        subject_hits[r["subject"]].append(r["is_correct"])
    return {
        subj: sum(hits) / len(hits)
        for subj, hits in subject_hits.items()
    }


def grade_accuracy(results: list[dict]) -> dict[str, float]:
    """Per-grade accuracy. Each dict must have keys: 'grade', 'is_correct'."""
    grade_hits: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        grade_hits[r["grade"]].append(r["is_correct"])
    return {
        grade: sum(hits) / len(hits)
        for grade, hits in grade_hits.items()
    }


def image_vs_text_accuracy(results: list[dict]) -> dict[str, float]:
    """
    Accuracy split by whether the question had an image.
    Each dict must have keys: 'has_image', 'is_correct'.
    """
    with_img = [r["is_correct"] for r in results if r.get("has_image")]
    text_only = [r["is_correct"] for r in results if not r.get("has_image")]
    out = {}
    if with_img:
        out["has_image_accuracy"] = sum(with_img) / len(with_img)
    if text_only:
        out["text_only_accuracy"] = sum(text_only) / len(text_only)
    return out
