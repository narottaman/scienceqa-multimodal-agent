"""Tests for src/evaluation/metrics.py — 9 tests"""
import pytest
from src.evaluation.metrics import (
    exact_match, subject_accuracy, grade_accuracy, image_vs_text_accuracy
)


def test_exact_match_correct():
    assert exact_match("B", "B") is True


def test_exact_match_case_insensitive():
    assert exact_match("a", "A") is True


def test_exact_match_parens():
    assert exact_match("(C)", "C") is True


def test_exact_match_wrong():
    assert exact_match("A", "B") is False


def test_subject_accuracy_single():
    results = [
        {"subject": "natural science", "is_correct": True},
        {"subject": "natural science", "is_correct": False},
    ]
    acc = subject_accuracy(results)
    assert acc["natural science"] == pytest.approx(0.5)


def test_subject_accuracy_multiple_subjects():
    results = [
        {"subject": "physics", "is_correct": True},
        {"subject": "chemistry", "is_correct": False},
        {"subject": "chemistry", "is_correct": True},
    ]
    acc = subject_accuracy(results)
    assert acc["physics"] == pytest.approx(1.0)
    assert acc["chemistry"] == pytest.approx(0.5)


def test_grade_accuracy():
    results = [
        {"grade": "grade 5", "is_correct": True},
        {"grade": "grade 5", "is_correct": True},
        {"grade": "grade 6", "is_correct": False},
    ]
    acc = grade_accuracy(results)
    assert acc["grade 5"] == pytest.approx(1.0)
    assert acc["grade 6"] == pytest.approx(0.0)


def test_image_vs_text_accuracy_split():
    results = [
        {"has_image": True,  "is_correct": True},
        {"has_image": True,  "is_correct": False},
        {"has_image": False, "is_correct": True},
    ]
    acc = image_vs_text_accuracy(results)
    assert "has_image_accuracy" in acc
    assert "text_only_accuracy" in acc
    assert acc["has_image_accuracy"] == pytest.approx(0.5)
    assert acc["text_only_accuracy"] == pytest.approx(1.0)


def test_image_vs_text_all_text():
    results = [{"has_image": False, "is_correct": True}]
    acc = image_vs_text_accuracy(results)
    assert "has_image_accuracy" not in acc
