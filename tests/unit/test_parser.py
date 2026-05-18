"""Tests for src/agent/parser.py — 10 tests"""
import pytest
from src.agent.parser import parse_model_output, extract_answer_letter


def test_parse_final_answer_with_parens():
    text = "Thought: I know it.\nFinal Answer: (B)"
    step = parse_model_output(text)
    assert step.is_final is True
    assert step.final_answer == "B"


def test_parse_final_answer_without_parens():
    text = "Thought: Clear.\nFinal Answer: C"
    step = parse_model_output(text)
    assert step.is_final is True
    assert step.final_answer == "C"


def test_parse_tool_call():
    text = "Thought: Need image analysis.\nAction: ImageAnalyzer\nAction Input: Describe the chart"
    step = parse_model_output(text)
    assert step.is_final is False
    assert step.action == "ImageAnalyzer"
    assert "chart" in step.action_input


def test_parse_calculator_call():
    text = "Thought: Do math.\nAction: Calculator\nAction Input: 2**8"
    step = parse_model_output(text)
    assert step.action == "Calculator"
    assert "2**8" in step.action_input


def test_parse_no_action_no_final():
    text = "Thought: Just thinking..."
    step = parse_model_output(text)
    assert step.is_final is False
    assert step.action is None
    assert "thinking" in step.thought


def test_parse_thought_captured():
    text = "Thought: The diagram shows a cell.\nFinal Answer: (A)"
    step = parse_model_output(text)
    assert "cell" in step.thought


def test_extract_answer_letter_bare():
    assert extract_answer_letter("The answer is B.") == "B"


def test_extract_answer_letter_with_parens():
    assert extract_answer_letter("I think (C) is correct.") == "C"


def test_extract_answer_letter_none():
    assert extract_answer_letter("No letter here 123") is None


def test_parse_final_answer_lowercase():
    text = "Thought: OK.\nFinal Answer: (d)"
    step = parse_model_output(text)
    assert step.final_answer == "D"
