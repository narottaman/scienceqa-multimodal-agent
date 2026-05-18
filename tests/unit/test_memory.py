"""Tests for src/agent/memory.py — 9 tests"""
import pytest
from src.agent.memory import AgentMemory


def _base_messages():
    return [
        {"role": "system", "content": "You are an agent."},
        {"role": "user",   "content": [{"type":"text","text":"Q?"}]},
    ]


def test_initialise_sets_messages():
    mem = AgentMemory()
    msgs = _base_messages()
    mem.initialise(msgs)
    assert len(mem.get_messages()) == 2


def test_add_assistant_turn():
    mem = AgentMemory()
    mem.initialise(_base_messages())
    mem.add_assistant_turn("Thought: hmm")
    assert len(mem.get_messages()) == 3
    assert mem.get_messages()[-1]["role"] == "assistant"


def test_add_observation():
    mem = AgentMemory()
    mem.initialise(_base_messages())
    mem.add_observation("Calculator", "42")
    assert mem.num_observations == 1
    last = mem.get_messages()[-1]
    assert "42" in last["content"][0]["text"]


def test_fifo_truncation():
    mem = AgentMemory(max_observations=2, truncate_strategy="fifo")
    mem.initialise(_base_messages())
    mem.add_observation("Tool", "obs0")
    mem.add_observation("Tool", "obs1")
    mem.add_observation("Tool", "obs2")   # triggers truncation
    assert mem.num_observations == 2
    texts = [m["content"][0]["text"] for m in mem.get_messages() if m["role"] == "user" and "Observation" in m["content"][0]["text"]]
    assert not any("obs0" in t for t in texts)


def test_num_observations_zero_initially():
    mem = AgentMemory()
    mem.initialise(_base_messages())
    assert mem.num_observations == 0


def test_get_messages_returns_copy():
    mem = AgentMemory()
    mem.initialise(_base_messages())
    msgs1 = mem.get_messages()
    msgs1.append({"role": "injected", "content": "x"})
    msgs2 = mem.get_messages()
    assert len(msgs2) == 2   # original unmodified


def test_keep_first_truncation():
    mem = AgentMemory(max_observations=2, truncate_strategy="keep_first")
    mem.initialise(_base_messages())
    mem.add_observation("Tool", "first")
    mem.add_observation("Tool", "second")
    mem.add_observation("Tool", "third")
    assert mem.num_observations == 2
    texts = [m["content"][0]["text"] for m in mem.get_messages() if m["role"] == "user" and "Observation" in m["content"][0]["text"]]
    assert any("first" in t for t in texts)


def test_observation_text_contains_tool_name():
    mem = AgentMemory()
    mem.initialise(_base_messages())
    mem.add_observation("ImageAnalyzer", "It shows a bar chart.")
    last = mem.get_messages()[-1]
    assert "ImageAnalyzer" in last["content"][0]["text"]


def test_multiple_assistant_turns():
    mem = AgentMemory()
    mem.initialise(_base_messages())
    mem.add_assistant_turn("Step 1")
    mem.add_assistant_turn("Step 2")
    assistant_turns = [m for m in mem.get_messages() if m["role"] == "assistant"]
    assert len(assistant_turns) == 2
