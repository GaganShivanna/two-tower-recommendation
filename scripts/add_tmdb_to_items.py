#!/usr/bin/env python3
"""Merge TMDB IDs from MovieLens links.csv into items.parquet."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def main() -> None:
    items_path = Path("data/processed/items.parquet")
    links_path = Path("data/raw/movielens/ml-latest-small/links.csv")
    movies_path = Path("data/raw/movielens/ml-latest-small/movies.csv")

    if not items_path.exists():
        print("Missing data/processed/items.parquet — run make movielens first")
        return
    if not links_path.exists() or not movies_path.exists():
        print("Missing MovieLens raw files — run make movielens first")
        return

    items = pd.read_parquet(items_path)
    movies = pd.read_csv(movies_path)[["movieId", "title"]]
    links = pd.read_csv(links_path)[["movieId", "tmdbId"]]

    merged = movies.merge(links, on="movieId", how="left")
    merged = merged.rename(columns={"tmdbId": "tmdb_id"})
    merged = merged.drop_duplicates(subset=["title"], keep="first")
    out = items.drop(columns=["tmdb_id"], errors="ignore").merge(
        merged[["title", "tmdb_id"]],
        on="title",
        how="left",
    )
    out.loc[out["tmdb_id"] == 0, "tmdb_id"] = pd.NA
    out = out.drop_duplicates(subset=["item_id"], keep="first")
    out.to_parquet(items_path, index=False)
    n = int(out["tmdb_id"].notna().sum())
    print(f"Updated {items_path} — {n}/{len(out)} items have tmdb_id")


if __name__ == "__main__":
    main()
