#!/usr/bin/env python3
"""
load_data.py — Download ScienceQA and save as Arrow/Parquet shards.

Runs as SLURM job slurm_00_data.sh (CPU-only, no GPU needed).
Saves each split as a processed HuggingFace Dataset on disk so that
the training job can load it fast without re-downloading.
"""
import argparse
import logging
import sys
from pathlib import Path

from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

HF_DATASET_ID = "derek-thomas/ScienceQA"
SPLITS = ["train", "validation", "test"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir",    required=True, help="Where to save processed datasets")
    p.add_argument("--hf_cache_dir",  default=None,  help="HuggingFace cache directory")
    p.add_argument("--splits",        nargs="+", default=SPLITS)
    p.add_argument("--max_samples",   type=int,  default=None, help="Cap for smoke testing")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading ScienceQA from HuggingFace: %s", HF_DATASET_ID)

    for split in args.splits:
        logger.info("Processing split: %s", split)
        ds = load_dataset(
            HF_DATASET_ID,
            split=split,
            cache_dir=args.hf_cache_dir,
            trust_remote_code=False,
        )
        if args.max_samples:
            ds = ds.select(range(min(args.max_samples, len(ds))))

        out_path = output_dir / split
        ds.save_to_disk(str(out_path))
        logger.info(
            "Saved %d examples to %s",
            len(ds), out_path,
        )

        # Print stats
        has_image = sum(1 for row in ds if row.get("image") is not None)
        logger.info(
            "  Split stats — total: %d | with image: %d | text-only: %d",
            len(ds), has_image, len(ds) - has_image,
        )

    logger.info("All splits saved to %s. Done.", output_dir)


if __name__ == "__main__":
    main()
