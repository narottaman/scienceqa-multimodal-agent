"""math_utils.py — Shared math helpers used by Calculator and tests."""
from __future__ import annotations
import re


def is_numeric_string(s: str) -> bool:
    """Return True if s represents a plain number (int or float)."""
    try:
        float(s.replace(",", ""))
        return True
    except ValueError:
        return False


def normalize_answer(answer: str) -> str:
    """
    Normalise a predicted answer string for comparison.
    Strips parentheses, whitespace, and uppercases single letters.
    """
    answer = answer.strip().strip("()")
    if len(answer) == 1 and answer.isalpha():
        return answer.upper()
    return answer.lower()


def safe_divide(a: float, b: float, default: float = 0.0) -> float:
    if b == 0:
        return default
    return a / b
