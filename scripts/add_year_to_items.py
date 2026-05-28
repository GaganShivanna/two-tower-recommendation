#!/usr/bin/env python3
"""Add year column to existing items.parquet if missing."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def main() -> None:
    path = Path("data/processed/items.parquet")
    if not path.exists():
        print("No items.parquet found")
        return
    items = pd.read_parquet(path)
    if "year" in items.columns and items["year"].notna().any():
        print("Year column already present")
        return
    if "title" not in items.columns:
        print("No title column — cannot infer year")
        return

    def extract(title: str) -> int | None:
        m = re.search(r"\((\d{4})\)", str(title))
        return int(m.group(1)) if m else None

    items["year"] = items["title"].apply(extract)
    items.to_parquet(path, index=False)
    print(f"Added year to {items['year'].notna().sum()} / {len(items)} items")


if __name__ == "__main__":
    main()
