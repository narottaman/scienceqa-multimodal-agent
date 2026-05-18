"""
prompt_templates.py — All prompt strings for SFT training and ReAct inference.

Why it exists: centralising prompts here means one edit propagates to both the
trainer and the agent. Every template is a pure function → easily unit-testable.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.data.schema import ScienceQASample

# ── System prompts ────────────────────────────────────────────────────────────

SFT_SYSTEM = (
    "You are a scientific reasoning assistant. "
    "When given a multiple-choice question (and optionally an image), "
    "reason carefully and output ONLY the letter of the correct answer "
    "followed by a brief justification.\n"
    "Format: Answer: (X)\nJustification: ..."
)

REACT_SYSTEM = (
    "You are a scientific reasoning agent with access to tools.\n"
    "Available tools:\n"
    "  - ImageAnalyzer: Describe or analyse an image. Input: a question about the image.\n"
    "  - Calculator: Evaluate a mathematical expression. Input: a Python-safe math string.\n"
    "  - CodeExecutor: Run a short Python snippet. Input: Python code as a string.\n\n"
    "Think step by step. At each step output:\n"
    "Thought: <your reasoning>\n"
    "Action: <ToolName>\n"
    "Action Input: <tool input>\n\n"
    "When you have enough information to answer:\n"
    "Thought: I know the answer.\n"
    "Final Answer: (X)\n\n"
    "NEVER output 'Final Answer' until you are certain."
)

# ── SFT prompt builder ────────────────────────────────────────────────────────

def build_sft_prompt(sample: "ScienceQASample") -> list[dict]:
    """
    Build Qwen2-VL chat messages list for SFT training.

    Returns:
        List of message dicts compatible with processor.apply_chat_template.
    """
    user_content: list[dict] = []

    if sample.has_image:
        user_content.append({"type": "image"})          # placeholder; processor fills actual pixels

    user_content.append({
        "type": "text",
        "text": (
            f"Question: {sample.question}\n\n"
            f"Choices:\n{sample.choices_formatted}\n\n"
            f"Context: {sample.lecture}"
        ),
    })

    labels = "ABCDEFGH"
    answer_letter = labels[sample.answer]
    assistant_text = (
        f"Answer: ({answer_letter})\n"
        f"Justification: {sample.solution}"
    )

    return [
        {"role": "system",    "content": SFT_SYSTEM},
        {"role": "user",      "content": user_content},
        {"role": "assistant", "content": assistant_text},
    ]


def build_react_prompt(sample: "ScienceQASample") -> list[dict]:
    """
    Build the initial messages list for a ReAct agent turn.
    The agent's loop.py will append Thought/Action/Observation turns.
    """
    user_content: list[dict] = []

    if sample.has_image:
        user_content.append({"type": "image"})

    user_content.append({
        "type": "text",
        "text": (
            f"Question: {sample.question}\n\n"
            f"Choices:\n{sample.choices_formatted}\n\n"
            f"Context: {sample.lecture}\n\n"
            "Think step-by-step. Use tools when needed."
        ),
    })

    return [
        {"role": "system", "content": REACT_SYSTEM},
        {"role": "user",   "content": user_content},
    ]


def build_observation_message(tool_name: str, observation: str) -> dict:
    """Wrap a tool observation as an assistant message for the next turn."""
    return {
        "role": "user",
        "content": [{"type": "text", "text": f"Observation ({tool_name}): {observation}"}],
    }
