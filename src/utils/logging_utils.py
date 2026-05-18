"""logging_utils.py — Consistent logger setup with rich formatting."""
from __future__ import annotations
import logging
import sys
from typing import Optional

try:
    from rich.logging import RichHandler
    _RICH = True
except ImportError:
    _RICH = False


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = RichHandler(rich_tracebacks=True) if _RICH else logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s", datefmt="[%X]"))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
