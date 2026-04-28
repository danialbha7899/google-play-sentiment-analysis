#!/usr/bin/env python3
"""
Read Pan Dataset.xlsx and write a CSV with id, user review, and task.

Source columns: id, review, class. The `class` column is written as `task` so the
output matches the shape of the Maalej extract (id, user review, task).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SOURCE_COLS = ["id", "review", "class"]
OUTPUT_NAMES = {"review": "user review", "class": "task"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent / "Pan Dataset.xlsx",
        help="Path to Pan Dataset.xlsx (default: alongside this script)",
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
        out_path = input_path.with_name(f"{input_path.stem}_review_task.csv")

    header = pd.read_excel(input_path, nrows=0)
    missing = [c for c in SOURCE_COLS if c not in header.columns]
    if missing:
        raise SystemExit(
            f"Expected columns {SOURCE_COLS}; missing {missing!r}. Found: {list(header.columns)}"
        )

    df = pd.read_excel(input_path, usecols=SOURCE_COLS)
    df = df.rename(columns=OUTPUT_NAMES)
    df = df[["id", "user review", "task"]]
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
