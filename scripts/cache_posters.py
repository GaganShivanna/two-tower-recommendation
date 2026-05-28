#!/usr/bin/env python3
"""Warm poster_cache.json using TMDB (if keyed) and Wikipedia thumbnails."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from recsys.serving.posters import load_poster_cache, lookup_tmdb_id, resolve_poster_url, save_poster_cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache movie poster URLs")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--limit", type=int, default=None, help="Max items to fetch")
    parser.add_argument("--delay", type=float, default=0.05, help="Seconds between requests")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    items = pd.read_parquet(data_dir / "items.parquet")
    cache = load_poster_cache(data_dir)
    fetched = 0
    skipped = 0

    for _, row in items.iterrows():
        if args.limit is not None and fetched >= args.limit:
            break
        iid = int(row["item_id"])
        key = str(iid)
        if key in cache and cache[key]:
            skipped += 1
            continue
        title = str(row.get("title", ""))
        tmdb_id = int(row["tmdb_id"]) if pd.notna(row.get("tmdb_id")) else None
        url = resolve_poster_url(iid, title, data_dir, tmdb_id)
        if url:
            fetched += 1
            if fetched % 50 == 0:
                print(f"  … cached {fetched} posters")
        time.sleep(args.delay)

    cache = load_poster_cache(data_dir)
    print(f"Done — {len(cache)} posters in cache ({fetched} new, {skipped} already cached)")


if __name__ == "__main__":
    main()
