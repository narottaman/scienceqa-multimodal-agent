"""Tests for src/agent/loop.py — 5 tests (mocked model)"""
import pytest
from unittest.mock import MagicMock, patch
from src.agent.loop import AgentConfig, MultimodalReActAgent
from src.agent.tools import Calculator, ToolRegistry


def _make_agent(generate_outputs):
    """Helper: build an agent whose model.generate returns canned outputs."""
    model = MagicMock()
    processor = MagicMock()

    # processor.apply_chat_template returns dummy string
    processor.apply_chat_template.return_value = "<prompt>"
    # processor returns dict with input_ids
    import torch
    processor.return_value = {"input_ids": torch.zeros(1, 5, dtype=torch.long)}
    processor.decode.side_effect = generate_outputs
    processor.tokenizer.eos_token_id = 0

    # model.generate returns ids
    model.generate.return_value = torch.zeros(1, 10, dtype=torch.long)

    registry = ToolRegistry([Calculator()])
    config = AgentConfig(max_steps=3)
    return MultimodalReActAgent(model, processor, registry, config)


def test_agent_config_defaults():
    cfg = AgentConfig()
    assert cfg.max_steps == 8
    assert cfg.device == "cuda"


def test_agent_config_custom():
    cfg = AgentConfig(max_steps=4, temperature=0.5)
    assert cfg.max_steps == 4
    assert cfg.temperature == 0.5


def test_agent_registry_tool_names():
    model = MagicMock()
    processor = MagicMock()
    reg = ToolRegistry([Calculator()])
    agent = MultimodalReActAgent(model, processor, reg, AgentConfig())
    assert "Calculator" in agent.tool_registry.tool_names


def test_agent_memory_initialised_on_run(sample_no_image):
    import torch
    model = MagicMock()
    processor = MagicMock()
    processor.apply_chat_template.return_value = "<prompt>"
    # Return dict-like object
    inputs_mock = {"input_ids": torch.zeros(1, 5, dtype=torch.long)}
    processor.return_value = inputs_mock
    processor.decode.return_value = "Final Answer: (A)"
    processor.tokenizer.eos_token_id = 0
    model.generate.return_value = torch.zeros(1, 10, dtype=torch.long)

    reg = ToolRegistry([Calculator()])
    agent = MultimodalReActAgent(model, processor, reg, AgentConfig(max_steps=1))

    # Patch processor() call to return something .to("cuda") works on
    class FakeInputs(dict):
        def to(self, device): return self

    processor.side_effect = lambda **kw: FakeInputs({"input_ids": torch.zeros(1, 5, dtype=torch.long)})

    with patch.object(agent, "_generate", return_value="Final Answer: (A)"):
        trace = agent.run(sample_no_image)

    assert trace.final_answer is not None


def test_agent_trace_has_correct_answer_field(sample_no_image):
    import torch
    model = MagicMock()
    processor = MagicMock()
    processor.apply_chat_template.return_value = "<prompt>"
    processor.return_value = {"input_ids": torch.zeros(1,5,dtype=torch.long)}
    processor.tokenizer.eos_token_id = 0
    model.generate.return_value = torch.zeros(1,10,dtype=torch.long)
    processor.decode.return_value = "Final Answer: (A)"
    reg = ToolRegistry([Calculator()])
    agent = MultimodalReActAgent(model, processor, reg, AgentConfig(max_steps=1))

    with patch.object(agent, "_generate", return_value="Final Answer: (A)"):
        trace = agent.run(sample_no_image)

    assert trace.correct_answer == sample_no_image.answer_text
