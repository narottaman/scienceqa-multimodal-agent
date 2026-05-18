"""Tests for src/utils/math_utils.py — 6 tests"""
import pytest
from src.utils.math_utils import is_numeric_string, normalize_answer, safe_divide


def test_is_numeric_integer():
    assert is_numeric_string("42") is True


def test_is_numeric_float():
    assert is_numeric_string("3.14") is True


def test_is_numeric_comma():
    assert is_numeric_string("1,000") is True


def test_is_numeric_false():
    assert is_numeric_string("hello") is False


def test_normalize_letter():
    assert normalize_answer("(b)") == "B"


def test_safe_divide_zero():
    assert safe_divide(5.0, 0.0, default=-1.0) == -1.0
