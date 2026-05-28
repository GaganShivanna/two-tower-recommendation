#!/usr/bin/env python3
"""Generate synthetic interaction data for local development."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--num-users", type=int, default=500)
    parser.add_argument("--num-items", type=int, default=2000)
    parser.add_argument("--num-interactions", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    users = pd.DataFrame({
        "user_id": np.arange(args.num_users),
        "features": [rng.random(8).tolist() for _ in range(args.num_users)],
    })
    items = pd.DataFrame({
        "item_id": np.arange(args.num_items),
        "category_id": rng.integers(0, 100, args.num_items),
        "features": [rng.random(16).tolist() for _ in range(args.num_items)],
    })

    interactions = []
    for _ in range(args.num_interactions):
        uid = int(rng.integers(0, args.num_users))
        iid = int(rng.integers(0, args.num_items))
        ts = int(rng.integers(1_700_000_000, 1_750_000_000))
        interactions.append({"user_id": uid, "item_id": iid, "timestamp": ts})
    interactions_df = pd.DataFrame(interactions).sort_values(["user_id", "timestamp"])

    users.to_parquet(out / "users.parquet", index=False)
    items.to_parquet(out / "items.parquet", index=False)
    interactions_df.to_parquet(out / "interactions.parquet", index=False)
    print(f"Wrote {len(users)} users, {len(items)} items, {len(interactions_df)} interactions to {out}")


if __name__ == "__main__":
    main()
