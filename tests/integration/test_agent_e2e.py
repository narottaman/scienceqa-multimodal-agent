"""Integration test: ReAct agent end-to-end with mocked generation."""
import pytest
import torch
from unittest.mock import MagicMock, patch
from src.agent.loop import AgentConfig, MultimodalReActAgent
from src.agent.tools import Calculator, ToolRegistry


def test_agent_correct_answer_direct(sample_no_image):
    model = MagicMock()
    processor = MagicMock()
    processor.apply_chat_template.return_value = "<prompt>"

    class FakeInputs(dict):
        def to(self, d): return self

    processor.side_effect = lambda **kw: FakeInputs({"input_ids": torch.zeros(1, 5, dtype=torch.long)})
    processor.tokenizer.eos_token_id = 0
    model.generate.return_value = torch.zeros(1, 10, dtype=torch.long)

    reg = ToolRegistry([Calculator()])
    agent = MultimodalReActAgent(model, processor, reg, AgentConfig(max_steps=2))

    # sample_no_image has answer=0 → letter A
    with patch.object(agent, "_generate", return_value="Thought: obvious.\nFinal Answer: (A)"):
        trace = agent.run(sample_no_image)

    assert trace.final_answer == "A"
    assert trace.is_correct is True


def test_agent_tool_call_then_answer(sample_no_image):
    """Agent calls Calculator once then answers."""
    model = MagicMock()
    processor = MagicMock()
    processor.apply_chat_template.return_value = "<prompt>"

    class FakeInputs(dict):
        def to(self, d): return self

    processor.side_effect = lambda **kw: FakeInputs({"input_ids": torch.zeros(1, 5, dtype=torch.long)})
    processor.tokenizer.eos_token_id = 0
    model.generate.return_value = torch.zeros(1, 10, dtype=torch.long)

    reg = ToolRegistry([Calculator()])
    agent = MultimodalReActAgent(model, processor, reg, AgentConfig(max_steps=3))

    outputs = iter([
        "Thought: Do math.\nAction: Calculator\nAction Input: 2+2",
        "Thought: Got 4.\nFinal Answer: (A)",
    ])
    with patch.object(agent, "_generate", side_effect=outputs):
        trace = agent.run(sample_no_image)

    assert trace.tool_calls == 1
    assert trace.final_answer == "A"
