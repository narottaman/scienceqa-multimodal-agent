"""Tests for src/agent/prompt_templates.py — 8 tests"""
import pytest
from src.agent.prompt_templates import (
    build_sft_prompt, build_react_prompt, build_observation_message, SFT_SYSTEM, REACT_SYSTEM
)


def test_sft_prompt_structure(sample_with_image):
    msgs = build_sft_prompt(sample_with_image)
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user", "assistant"]


def test_sft_prompt_has_image_token(sample_with_image):
    msgs = build_sft_prompt(sample_with_image)
    user_content = msgs[1]["content"]
    types = [c["type"] for c in user_content]
    assert "image" in types


def test_sft_prompt_no_image_token(sample_no_image):
    msgs = build_sft_prompt(sample_no_image)
    user_content = msgs[1]["content"]
    types = [c["type"] for c in user_content]
    assert "image" not in types


def test_sft_assistant_answer_format(sample_with_image):
    msgs = build_sft_prompt(sample_with_image)
    assistant_text = msgs[2]["content"]
    assert "Answer: (B)" in assistant_text   # answer=1 → B


def test_react_prompt_system(sample_no_image):
    msgs = build_react_prompt(sample_no_image)
    assert msgs[0]["role"] == "system"
    assert "ImageAnalyzer" in msgs[0]["content"]


def test_react_prompt_no_image_no_image_token(sample_no_image):
    msgs = build_react_prompt(sample_no_image)
    user_content = msgs[1]["content"]
    types = [c["type"] for c in user_content]
    assert "image" not in types


def test_observation_message_format():
    msg = build_observation_message("Calculator", "42")
    assert msg["role"] == "user"
    assert "Calculator" in msg["content"][0]["text"]
    assert "42" in msg["content"][0]["text"]


def test_sft_system_constant():
    assert "multiple-choice" in SFT_SYSTEM
    assert "Answer: (X)" in SFT_SYSTEM
