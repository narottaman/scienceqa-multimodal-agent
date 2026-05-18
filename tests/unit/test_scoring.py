"""Tests for src/evaluation/scoring.py — 7 tests"""
import json
import pytest
import tempfile
from pathlib import Path
from src.evaluation.scoring import score_trace, write_predictions, load_predictions
from src.data.schema import AgentTrace


def _make_trace(is_correct, steps, tools):
    t = AgentTrace(sample_id=7, question="Q?", correct_answer="Blue")
    t.final_answer = "B" if is_correct else "A"
    t.is_correct = is_correct
    t.num_steps = steps
    t.tool_calls = tools
    return t


def test_score_trace_correct(sample_with_image):
    trace = _make_trace(True, 2, 1)
    result = score_trace(trace, sample_with_image)
    assert result["is_correct"] is True
    assert result["predicted"] == "B"


def test_score_trace_incorrect(sample_with_image):
    trace = _make_trace(False, 3, 0)
    result = score_trace(trace, sample_with_image)
    assert result["is_correct"] is False


def test_score_trace_has_image(sample_with_image):
    trace = _make_trace(True, 1, 0)
    result = score_trace(trace, sample_with_image)
    assert result["has_image"] is True


def test_score_trace_no_image(sample_no_image):
    trace = _make_trace(True, 1, 0)
    result = score_trace(trace, sample_no_image)
    assert result["has_image"] is False


def test_score_trace_subject(sample_with_image):
    trace = _make_trace(True, 1, 0)
    result = score_trace(trace, sample_with_image)
    assert result["subject"] == "natural science"


def test_write_and_load_predictions(sample_with_image):
    trace = _make_trace(True, 2, 1)
    results = [score_trace(trace, sample_with_image)]
    with tempfile.TemporaryDirectory() as tmpdir:
        path = f"{tmpdir}/preds.jsonl"
        write_predictions(results, path)
        loaded = load_predictions(path)
    assert len(loaded) == 1
    assert loaded[0]["is_correct"] is True


def test_score_trace_num_steps(sample_with_image):
    trace = _make_trace(True, 5, 3)
    result = score_trace(trace, sample_with_image)
    assert result["num_steps"] == 5
    assert result["tool_calls"] == 3
