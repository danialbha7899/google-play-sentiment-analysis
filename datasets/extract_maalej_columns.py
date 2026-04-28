#!/usr/bin/env python3
"""
Read Maalej Dataset.xlsx and write a CSV with id, user review, and task.

Source columns: review, task (the review text is in `review`).
Adds a 1-based `id` in the first column for row tracking.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SOURCE_COLS = ["review", "task"]
OUTPUT_NAMES = {"review": "user review"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent / "Maalej Dataset.xlsx",
        help="Path to Maalej Dataset.xlsx (default: alongside this script)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (default: <input_stem>_review_task.csv next to input)",
    )
    args = parser.parse_args()

    input_path: Path = args.input
    if not input_path.is_file():
        raise SystemExit(f"Input file not found: {input_path}")

    out_path = args.output
    if out_path is None:
        out_path = input_path.with_name(
            f"{input_path.stem}_review_task.csv"
        )

    df = pd.read_excel(input_path, usecols=SOURCE_COLS)
    df = df.rename(columns=OUTPUT_NAMES)
    df = df[["user review", "task"]]
    df.insert(0, "id", range(1, len(df) + 1))
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
