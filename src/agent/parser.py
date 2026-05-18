"""
parser.py — Parse raw model output text into structured ReAct fields.

Why it exists: regex-based extraction of Thought / Action / Action Input /
Final Answer lives here so loop.py stays clean and parser logic is testable
without running the model.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class ParsedStep:
    thought: str = ""
    action: Optional[str] = None        # None means no tool call this step
    action_input: str = ""
    final_answer: Optional[str] = None  # e.g. "A", "B", "(C)", ...
    raw_text: str = ""
    is_final: bool = False


# Regexes ─────────────────────────────────────────────────────────────────────
_THOUGHT_RE   = re.compile(r"Thought:\s*(.+?)(?=\nAction:|\nFinal Answer:|$)", re.S)
_ACTION_RE    = re.compile(r"Action:\s*(\w+)")
_INPUT_RE     = re.compile(r"Action Input:\s*(.+?)(?=\nObservation:|\nThought:|$)", re.S)
_FINAL_RE     = re.compile(r"Final Answer:\s*\(?([A-Fa-f])\)?", re.S | re.I)
_LETTER_RE    = re.compile(r"\(?([A-Fa-f])\)?")   # fallback bare letter


def parse_model_output(text: str) -> ParsedStep:
    """
    Parse one model-generation turn into a ParsedStep.

    Priority:
      1. If 'Final Answer:' present → is_final=True
      2. If 'Action:' present → tool call
      3. Otherwise → bare thought (agent will retry or stop)
    """
    step = ParsedStep(raw_text=text)

    # ── Final answer ──────────────────────────────────────────────────────────
    fa_match = _FINAL_RE.search(text)
    if fa_match:
        step.final_answer = fa_match.group(1).upper()
        step.is_final = True
        thought_match = _THOUGHT_RE.search(text)
        step.thought = thought_match.group(1).strip() if thought_match else ""
        return step

    # ── Tool call ─────────────────────────────────────────────────────────────
    thought_match = _THOUGHT_RE.search(text)
    action_match  = _ACTION_RE.search(text)
    input_match   = _INPUT_RE.search(text)

    step.thought      = thought_match.group(1).strip() if thought_match else ""
    step.action       = action_match.group(1).strip()  if action_match  else None
    step.action_input = input_match.group(1).strip()   if input_match   else ""

    return step


def extract_answer_letter(text: str) -> Optional[str]:
    """
    Fallback: pull the first A-F letter from arbitrary model text.
    Used when the model doesn't follow the exact 'Final Answer:' format.
    """
    m = _LETTER_RE.search(text)
    return m.group(1).upper() if m else None
