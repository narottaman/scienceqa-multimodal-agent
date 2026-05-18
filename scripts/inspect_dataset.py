#!/usr/bin/env python3
"""
inspect_dataset.py — Print schema, sample counts, and example rows.
Useful for sanity-checking after load_data.py and before training.
"""
import argparse
from pathlib import Path
from datasets import load_from_disk


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--split",    default="train")
    p.add_argument("--n_examples", type=int, default=3)
    args = p.parse_args()

    ds = load_from_disk(str(Path(args.data_dir) / args.split))
    print(f"\n=== ScienceQA | split={args.split} | n={len(ds)} ===")
    print("Features:", ds.features)
    print(f"\nFirst {args.n_examples} rows:")
    for i in range(min(args.n_examples, len(ds))):
        row = ds[i]
        print(f"\n[{i}] Q: {row['question']}")
        print(f"     Choices: {row['choices']}")
        print(f"     Answer: {row['answer']} | Subject: {row['subject']} | Grade: {row['grade']}")
        print(f"     Has image: {row.get('image') is not None}")


if __name__ == "__main__":
    main()
