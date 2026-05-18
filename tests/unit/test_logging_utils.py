"""Tests for src/utils/logging_utils.py — 2 tests"""
import logging
from src.utils.logging_utils import get_logger


def test_get_logger_returns_logger():
    logger = get_logger("test_module")
    assert isinstance(logger, logging.Logger)


def test_get_logger_has_handler():
    logger = get_logger("test_module_2")
    assert len(logger.handlers) > 0
