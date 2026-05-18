"""
loader.py — Downloads and caches ScienceQA from HuggingFace, returns
ScienceQASample objects.

Dataset: derek-thomas/ScienceQA  (21,208 multimodal QA examples)
  - train: 12,726  | val: 4,241  | test: 4,241
  - Each example may have an image (PIL) stored in the 'image' field.

Why this file exists: a single, tested entry-point for raw data keeps the
preprocessor, trainer, and eval scripts decoupled from HF Dataset internals.
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Iterator, Optional

from datasets import load_dataset, Dataset
from PIL import Image

from src.data.schema import ScienceQASample

logger = logging.getLogger(__name__)

HF_DATASET_ID = "derek-thomas/ScienceQA"
VALID_SPLITS = ("train", "validation", "test")


def load_scienceqa(
    split: str,
    hf_cache_dir: Optional[str] = None,
    streaming: bool = False,
) -> Dataset:
    """
    Load the raw HuggingFace ScienceQA dataset for *split*.

    Args:
        split: one of "train", "validation", "test"
        hf_cache_dir: path to HF cache (e.g. /scratch/ngangada/hf_cache)
        streaming: if True, use IterableDataset (saves disk, slower iteration)

    Returns:
        datasets.Dataset (or IterableDataset when streaming=True)
    """
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got '{split}'")

    logger.info("Loading ScienceQA split='%s' from HF hub...", split)
    ds = load_dataset(
        HF_DATASET_ID,
        split=split,
        cache_dir=hf_cache_dir,
        streaming=streaming,
        trust_remote_code=False,
    )
    logger.info("Loaded %s examples for split '%s'.", len(ds) if not streaming else "?", split)
    return ds


def iter_samples(
    split: str,
    hf_cache_dir: Optional[str] = None,
    max_samples: Optional[int] = None,
    image_only: bool = False,
) -> Iterator[ScienceQASample]:
    """
    Iterate over ScienceQA as typed ScienceQASample objects.

    Args:
        split: dataset split
        hf_cache_dir: HF cache directory
        max_samples: optional cap (useful for smoke-testing)
        image_only: if True, skip text-only examples (no image)

    Yields:
        ScienceQASample
    """
    ds = load_scienceqa(split, hf_cache_dir=hf_cache_dir)
    count = 0
    for idx, row in enumerate(ds):
        if max_samples is not None and count >= max_samples:
            break
        sample = _row_to_sample(idx, row)
        if image_only and not sample.has_image:
            continue
        yield sample
        count += 1


def _row_to_sample(idx: int, row: dict) -> ScienceQASample:
    """Convert a raw HF dataset row dict into a ScienceQASample."""
    choices = row.get("choices", [])
    # HF ScienceQA stores answer as 0-indexed int
    answer_idx = int(row.get("answer", 0))
    image = row.get("image", None)          # PIL.Image or None
    has_image = image is not None

    return ScienceQASample(
        sample_id=idx,
        question=row.get("question", ""),
        choices=choices,
        answer=answer_idx,
        lecture=row.get("lecture", ""),
        solution=row.get("solution", ""),
        subject=row.get("subject", ""),
        topic=row.get("topic", ""),
        category=row.get("category", ""),
        skill=row.get("skill", ""),
        grade=row.get("grade", ""),
        has_image=has_image,
        image=image if has_image else None,
    )
