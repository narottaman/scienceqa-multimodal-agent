"""
tools.py — Tool implementations for the ScienceQA multimodal agent.

Tools:
  1. ImageAnalyzer   — runs Qwen2-VL on the episode's image to answer a question
  2. Calculator      — evaluates a safe math expression via sympy/numexpr
  3. CodeExecutor    — runs restricted Python with RestrictedPython
  4. ToolRegistry    — dispatches tool calls by name

Why it exists: keeping tool logic separate from the loop means each tool
can be unit-tested in isolation and swapped without touching agent logic.
"""
from __future__ import annotations
import logging
import math
import signal
import statistics
import textwrap
from abc import ABC, abstractmethod
from typing import Optional

import sympy
from PIL import Image

logger = logging.getLogger(__name__)


# ── Base class ────────────────────────────────────────────────────────────────

class BaseTool(ABC):
    name: str
    description: str

    @abstractmethod
    def run(self, tool_input: str, **kwargs) -> str:
        """Execute the tool and return a string observation."""


# ── ImageAnalyzer ─────────────────────────────────────────────────────────────

class ImageAnalyzer(BaseTool):
    """
    Calls Qwen2-VL to answer a question about the episode's image.

    The model + processor are loaded once and shared with the main agent;
    they are passed in at construction time (not reloaded per call).
    """
    name = "ImageAnalyzer"
    description = "Answer a question about the provided scientific image."

    def __init__(self, model, processor, max_new_tokens: int = 256, device: str = "cuda"):
        self.model = model
        self.processor = processor
        self.max_new_tokens = max_new_tokens
        self.device = device

    def run(self, tool_input: str, image: Optional[Image.Image] = None, **kwargs) -> str:
        """
        Args:
            tool_input: natural-language question about the image
            image: PIL Image (from the current episode's sample)

        Returns:
            Model's answer as a string, or error message.
        """
        if image is None:
            return "No image is available for this question."

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": tool_input},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text], images=[image], return_tensors="pt"
        ).to(self.device)

        import torch
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        # Decode only the newly generated tokens
        new_tokens = output_ids[:, inputs["input_ids"].shape[1]:]
        return self.processor.decode(new_tokens[0], skip_special_tokens=True).strip()


# ── Calculator ────────────────────────────────────────────────────────────────

_SAFE_MATH_NAMES = {
    k: v for k, v in vars(math).items() if not k.startswith("_")
}
_SAFE_MATH_NAMES.update({"abs": abs, "round": round, "min": min, "max": max})


class Calculator(BaseTool):
    """
    Evaluates a mathematical expression safely.
    Uses sympy.sympify for symbolic math; falls back to eval in a
    restricted namespace for numeric expressions.

    Input examples:
        "2 ** 10"
        "sqrt(144) + log(e)"
        "integrate(x**2, (x, 0, 3))"
    """
    name = "Calculator"
    description = "Evaluate a mathematical expression. Input: Python-safe math string."

    def __init__(self, timeout_seconds: int = 5):
        self.timeout_seconds = timeout_seconds

    def run(self, tool_input: str, **kwargs) -> str:
        expr = tool_input.strip()
        # Safety: block dangerous patterns
        forbidden = ["import", "__", "open", "exec", "eval", "os.", "sys."]
        for bad in forbidden:
            if bad in expr:
                return f"Error: forbidden expression pattern '{bad}'"
        try:
            result = sympy.sympify(expr, locals={"pi": sympy.pi, "e": sympy.E})
            return str(sympy.simplify(result))
        except Exception as sym_err:
            logger.debug("sympy failed (%s), trying numexpr...", sym_err)
        try:
            import numexpr as ne
            result = ne.evaluate(expr)
            return str(float(result))
        except Exception as ne_err:
            return f"Error evaluating expression: {ne_err}"


# ── CodeExecutor ──────────────────────────────────────────────────────────────

class CodeExecutor(BaseTool):
    """
    Runs a short Python snippet in a restricted namespace.
    Uses RestrictedPython to block filesystem/network access.
    Output is captured from print() or the final expression.
    """
    name = "CodeExecutor"
    description = "Execute a short Python snippet. Return printed output or result."

    ALLOWED_IMPORTS = {"math", "statistics", "sympy", "numpy"}

    def __init__(self, timeout_seconds: int = 10):
        self.timeout_seconds = timeout_seconds

    def run(self, tool_input: str, **kwargs) -> str:
        from RestrictedPython import compile_restricted, safe_globals
        from io import StringIO
        import sys

        code = textwrap.dedent(tool_input.strip())
        try:
            byte_code = compile_restricted(code, filename="<agent>", mode="exec")
        except SyntaxError as e:
            return f"SyntaxError: {e}"

        captured = StringIO()
        restricted_globals = {
            **safe_globals,
            "_print_": lambda *a, **kw: print(*a, file=captured, **kw),
            "math": math,
            "statistics": statistics,
        }
        try:
            exec(byte_code, restricted_globals)  # noqa: S102
            output = captured.getvalue().strip()
            return output if output else "(no output)"
        except Exception as e:
            return f"RuntimeError: {e}"


# ── ToolRegistry ──────────────────────────────────────────────────────────────

class ToolRegistry:
    """Dispatches tool calls by name. Acts as the single interface for loop.py."""

    def __init__(self, tools: list[BaseTool]):
        self._registry: dict[str, BaseTool] = {t.name: t for t in tools}

    def call(self, tool_name: str, tool_input: str, **kwargs) -> str:
        """
        Execute a named tool.

        Args:
            tool_name: must match BaseTool.name exactly (case-sensitive)
            tool_input: raw string input for the tool
            **kwargs: passed through (e.g. image= for ImageAnalyzer)

        Returns:
            Tool observation as a string (never raises; errors returned as string).
        """
        if tool_name not in self._registry:
            available = list(self._registry.keys())
            return f"Error: unknown tool '{tool_name}'. Available: {available}"
        try:
            return self._registry[tool_name].run(tool_input, **kwargs)
        except Exception as e:
            logger.exception("Tool '%s' raised an unexpected error.", tool_name)
            return f"Error in tool '{tool_name}': {e}"

    @property
    def tool_names(self) -> list[str]:
        return list(self._registry.keys())
