"""
schema.py — Typed dataclass definitions for ScienceQA examples.

Why it exists: enforces a single canonical representation of a ScienceQA
sample throughout the pipeline (loader → preprocessor → collator → trainer).
Avoids dict-key typos and makes IDE autocomplete work.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from PIL import Image


@dataclass
class ScienceQASample:
    """One ScienceQA example (may or may not have an image)."""
    sample_id: int
    question: str
    choices: list[str]                  # e.g. ["A", "B", "C", "D"]
    answer: int                         # 0-indexed correct choice index
    lecture: str
    solution: str
    subject: str                        # "natural science" | "social science" | "language science"
    topic: str
    category: str
    skill: str
    grade: str
    has_image: bool
    image: Optional[Image.Image] = None # PIL image or None

    @property
    def answer_text(self) -> str:
        """Return the text of the correct choice."""
        return self.choices[self.answer]

    @property
    def choices_formatted(self) -> str:
        """Format choices as '(A) text\\n(B) text ...'"""
        labels = "ABCDEFGH"
        return "\n".join(f"({labels[i]}) {c}" for i, c in enumerate(self.choices))


@dataclass
class AgentTrace:
    """Full ReAct trace produced by the agent for one sample."""
    sample_id: int
    question: str
    steps: list[TraceStep] = field(default_factory=list)
    final_answer: Optional[str] = None
    correct_answer: str = ""
    is_correct: bool = False
    num_steps: int = 0
    tool_calls: int = 0


@dataclass
class TraceStep:
    """One Think→Act→Observe cycle within a ReAct trace."""
    step_idx: int
    thought: str
    action: str           # tool name
    action_input: str
    observation: str
