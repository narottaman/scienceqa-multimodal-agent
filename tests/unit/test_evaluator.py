"""Tests for src/evaluation/evaluator.py — 2 tests (aggregation logic only)"""
import pytest
from src.evaluation.evaluator import DirectDecodeEvaluator


def test_evaluator_aggregate():
    mock_results = [
        {"is_correct": True,  "subject": "physics", "grade": "g5", "has_image": True},
        {"is_correct": False, "subject": "physics", "grade": "g5", "has_image": False},
    ]
    ev = object.__new__(DirectDecodeEvaluator)
    metrics = ev._aggregate(mock_results)
    assert metrics["exact_match"] == pytest.approx(0.5)
    assert "physics" in metrics
    assert metrics["n_samples"] == 2


def test_evaluator_aggregate_all_correct():
    results = [
        {"is_correct": True, "subject": "biology", "grade": "g3", "has_image": False}
    ]
    ev = object.__new__(DirectDecodeEvaluator)
    metrics = ev._aggregate(results)
    assert metrics["exact_match"] == pytest.approx(1.0)
