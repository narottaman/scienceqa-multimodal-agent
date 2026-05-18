"""Tests for src/data/schema.py — 8 tests"""
import pytest
from PIL import Image
from src.data.schema import ScienceQASample, AgentTrace, TraceStep


def _make_sample(**kwargs):
    defaults = dict(
        sample_id=0, question="Q?", choices=["A","B","C"], answer=0,
        lecture="L", solution="S", subject="sci", topic="T",
        category="C", skill="K", grade="g3", has_image=False, image=None,
    )
    defaults.update(kwargs)
    return ScienceQASample(**defaults)


def test_answer_text_correct():
    s = _make_sample(choices=["Alpha","Beta","Gamma"], answer=1)
    assert s.answer_text == "Beta"


def test_choices_formatted_single():
    s = _make_sample(choices=["Only"], answer=0)
    assert s.choices_formatted == "(A) Only"


def test_choices_formatted_multiple():
    s = _make_sample(choices=["X","Y","Z"], answer=0)
    lines = s.choices_formatted.split("\n")
    assert lines[0] == "(A) X"
    assert lines[2] == "(C) Z"


def test_has_image_false():
    s = _make_sample(has_image=False, image=None)
    assert s.has_image is False
    assert s.image is None


def test_has_image_true():
    img = Image.new("RGB", (10,10))
    s = _make_sample(has_image=True, image=img)
    assert s.has_image is True


def test_agent_trace_defaults():
    t = AgentTrace(sample_id=5, question="Q?", correct_answer="A")
    assert t.final_answer is None
    assert t.is_correct is False
    assert t.num_steps == 0
    assert t.tool_calls == 0


def test_trace_step_fields():
    step = TraceStep(step_idx=2, thought="ok", action="Calc", action_input="1+1", observation="2")
    assert step.action == "Calc"
    assert step.observation == "2"


def test_sample_with_four_choices():
    s = _make_sample(choices=["A","B","C","D"], answer=3)
    assert s.answer_text == "D"
    assert "(D) D" in s.choices_formatted
