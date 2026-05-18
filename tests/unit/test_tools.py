"""Tests for src/agent/tools.py — 12 tests (no GPU required)"""
import pytest
from src.agent.tools import Calculator, CodeExecutor, ToolRegistry, BaseTool


# ── Calculator ─────────────────────────────────────────────────────────────────

def test_calculator_simple_arithmetic():
    calc = Calculator()
    result = calc.run("2 + 2")
    assert result.strip() == "4"


def test_calculator_power():
    calc = Calculator()
    result = calc.run("2**10")
    assert "1024" in result


def test_calculator_sqrt():
    calc = Calculator()
    result = calc.run("sqrt(144)")
    assert "12" in result


def test_calculator_blocks_import():
    calc = Calculator()
    result = calc.run("import os")
    assert "forbidden" in result.lower() or "Error" in result


def test_calculator_blocks_dunder():
    calc = Calculator()
    result = calc.run("__import__('os')")
    assert "forbidden" in result.lower() or "Error" in result


def test_calculator_division():
    calc = Calculator()
    result = calc.run("10 / 4")
    assert "2.5" in result


# ── CodeExecutor ───────────────────────────────────────────────────────────────

def test_code_executor_print():
    ex = CodeExecutor()
    result = ex.run("print(3 + 3)")
    assert "6" in result


def test_code_executor_syntax_error():
    ex = CodeExecutor()
    result = ex.run("def bad(: pass")
    assert "SyntaxError" in result


def test_code_executor_no_output():
    ex = CodeExecutor()
    result = ex.run("x = 5")
    assert "no output" in result.lower() or result == "(no output)"


# ── ToolRegistry ───────────────────────────────────────────────────────────────

def test_registry_unknown_tool():
    reg = ToolRegistry([Calculator()])
    result = reg.call("UnknownTool", "input")
    assert "unknown tool" in result.lower()


def test_registry_dispatches_calculator():
    reg = ToolRegistry([Calculator()])
    result = reg.call("Calculator", "1 + 1")
    assert "2" in result


def test_registry_tool_names():
    reg = ToolRegistry([Calculator(), CodeExecutor()])
    assert "Calculator" in reg.tool_names
    assert "CodeExecutor" in reg.tool_names
