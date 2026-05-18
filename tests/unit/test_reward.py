"""Tests for src/agent/reward.py — 8 tests"""
import pytest
from src.agent.reward import (
    exact_match_reward, format_reward, efficiency_reward, combined_reward, RewardWeights
)
from src.data.schema import AgentTrace


def _make_trace(is_correct=True, num_steps=3, tool_calls=0, final_answer="A"):
    t = AgentTrace(sample_id=0, question="Q?", correct_answer="Alpha")
    t.is_correct = is_correct
    t.num_steps = num_steps
    t.tool_calls = tool_calls
    t.final_answer = final_answer
    return t


def test_exact_match_correct():
    assert exact_match_reward(_make_trace(is_correct=True)) == 1.0


def test_exact_match_incorrect():
    assert exact_match_reward(_make_trace(is_correct=False)) == 0.0


def test_exact_match_no_answer():
    t = _make_trace(); t.final_answer = None
    assert exact_match_reward(t) == 0.0


def test_format_reward_full():
    text = "Thought: reasoning\nAction: Calculator\nFinal Answer: (A)"
    assert format_reward(text) == 1.0


def test_format_reward_partial():
    text = "Thought: something"
    score = format_reward(text)
    assert 0.0 < score < 1.0


def test_format_reward_empty():
    assert format_reward("") == 0.0


def test_efficiency_reward_one_step():
    t = _make_trace(is_correct=True, num_steps=1)
    assert efficiency_reward(t, max_steps=8) == 0.5


def test_combined_reward_correct_fast():
    t = _make_trace(is_correct=True, num_steps=1)
    text = "Thought: easy.\nFinal Answer: (A)"
    r = combined_reward(t, last_raw_output=text, weights=RewardWeights())
    assert r > 1.0   # exact_match(1.0) + efficiency(0.5) + format(...)
