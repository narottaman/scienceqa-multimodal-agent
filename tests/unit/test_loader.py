"""Tests for src/data/loader.py — 5 tests (mocked HF calls)"""
import pytest
from unittest.mock import patch, MagicMock
from PIL import Image
from src.data.loader import _row_to_sample, iter_samples


def _make_row(**kwargs):
    defaults = {
        "question": "What is photosynthesis?",
        "choices": ["A", "B", "C"],
        "answer": 0,
        "lecture": "Plants make food.",
        "solution": "Using sunlight.",
        "subject": "natural science",
        "topic": "biology",
        "category": "plant biology",
        "skill": "concept recall",
        "grade": "grade 4",
        "image": None,
    }
    defaults.update(kwargs)
    return defaults


def test_row_to_sample_no_image():
    row = _make_row()
    s = _row_to_sample(0, row)
    assert s.has_image is False
    assert s.image is None


def test_row_to_sample_with_image():
    img = Image.new("RGB", (10,10))
    row = _make_row(image=img)
    s = _row_to_sample(1, row)
    assert s.has_image is True


def test_row_to_sample_choices():
    row = _make_row(choices=["X","Y","Z"], answer=2)
    s = _row_to_sample(0, row)
    assert s.answer == 2
    assert s.choices == ["X","Y","Z"]


def test_row_to_sample_subject():
    row = _make_row(subject="social science")
    s = _row_to_sample(0, row)
    assert s.subject == "social science"


def test_row_to_sample_sample_id():
    row = _make_row()
    s = _row_to_sample(99, row)
    assert s.sample_id == 99
