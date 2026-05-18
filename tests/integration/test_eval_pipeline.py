"""Integration test: scoring + metrics pipeline with synthetic data."""
import pytest
from src.evaluation.metrics import exact_match, subject_accuracy, image_vs_text_accuracy
from src.evaluation.scoring import score_trace
from src.data.schema import AgentTrace, ScienceQASample
from PIL import Image


def _make_sample(answer=0, subject="physics", has_image=False):
    return ScienceQASample(
        sample_id=0, question="Q?",
        choices=["Alpha","Beta","Gamma","Delta"],
        answer=answer,
        lecture="", solution="",
        subject=subject, topic="", category="",
        skill="", grade="grade 5",
        has_image=has_image,
        image=Image.new("RGB",(10,10)) if has_image else None,
    )


def _make_trace(final_answer, is_correct):
    t = AgentTrace(sample_id=0, question="Q?", correct_answer="Alpha")
    t.final_answer = final_answer
    t.is_correct = is_correct
    t.num_steps = 2
    t.tool_calls = 1
    return t


def test_full_scoring_pipeline_correct():
    s = _make_sample(answer=0, subject="biology")
    trace = _make_trace("A", True)
    result = score_trace(trace, s)
    assert result["is_correct"] is True
    assert result["predicted"] == "A"
    assert result["subject"] == "biology"


def test_full_scoring_pipeline_incorrect():
    s = _make_sample(answer=0)
    trace = _make_trace("C", False)
    result = score_trace(trace, s)
    assert result["is_correct"] is False


def test_aggregate_metrics_from_results():
    results = [
        {"subject": "physics", "grade": "g5", "has_image": True,  "is_correct": True},
        {"subject": "physics", "grade": "g5", "has_image": False, "is_correct": False},
        {"subject": "biology", "grade": "g6", "has_image": True,  "is_correct": True},
    ]
    subj = subject_accuracy(results)
    assert subj["physics"] == pytest.approx(0.5)
    assert subj["biology"] == pytest.approx(1.0)


def test_image_accuracy_correct_split():
    results = [
        {"has_image": True,  "is_correct": True},
        {"has_image": False, "is_correct": False},
    ]
    acc = image_vs_text_accuracy(results)
    assert acc["has_image_accuracy"] == pytest.approx(1.0)
    assert acc["text_only_accuracy"] == pytest.approx(0.0)
