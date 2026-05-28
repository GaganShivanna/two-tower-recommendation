#!/usr/bin/env python3
"""Download MovieLens (latest-small) and convert to project parquet format."""

from __future__ import annotations

import re
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import yaml

MLENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def _genre_vector(genres: str, genre_to_idx: dict[str, int], dim: int = 16) -> list[float]:
    vec = [0.0] * dim
    for g in genres.split("|"):
        if g in genre_to_idx:
            vec[genre_to_idx[g] % dim] = 1.0
    if sum(vec) == 0:
        vec[0] = 1.0
    return vec


def _extract_year(title: str) -> int | None:
    match = re.search(r"\((\d{4})\)", str(title))
    return int(match.group(1)) if match else None


def prepare(
    output_dir: Path,
    config_out: Path,
    min_ratings_per_user: int = 10,
    min_rating: float = 4.0,
    max_users: int | None = None,
    max_items: int | None = None,
) -> None:
    raw_dir = output_dir.parent / "raw" / "movielens"
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "ml-latest-small.zip"

    if not (raw_dir / "ml-latest-small").exists():
        print(f"Downloading MovieLens from {MLENS_URL} …")
        urlretrieve(MLENS_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(raw_dir)

    base = raw_dir / "ml-latest-small"
    movies = pd.read_csv(base / "movies.csv")
    ratings = pd.read_csv(base / "ratings.csv")
    links_path = base / "links.csv"
    links = pd.read_csv(links_path) if links_path.exists() else None

    ratings = ratings[ratings["rating"] >= min_rating]
    counts = ratings.groupby("userId").size()
    keep_users = counts[counts >= min_ratings_per_user].index
    ratings = ratings[ratings["userId"].isin(keep_users)]

    if max_users:
        top_users = ratings.groupby("userId").size().sort_values(ascending=False).head(max_users).index
        ratings = ratings[ratings["userId"].isin(top_users)]

    item_counts = ratings.groupby("movieId").size().sort_values(ascending=False)
    if max_items:
        keep_movies = item_counts.head(max_items).index
        ratings = ratings[ratings["movieId"].isin(keep_movies)]

    movies = movies[movies["movieId"].isin(ratings["movieId"].unique())]

    user_ids = sorted(ratings["userId"].unique())
    item_ids = sorted(ratings["movieId"].unique())
    user_map = {old: new for new, old in enumerate(user_ids)}
    item_map = {old: new for new, old in enumerate(item_ids)}

    ratings["user_id"] = ratings["userId"].map(user_map)
    ratings["item_id"] = ratings["movieId"].map(item_map)
    ratings["timestamp"] = ratings["timestamp"].astype(int)

    movies["item_id"] = movies["movieId"].map(item_map)
    movies = movies.dropna(subset=["item_id"])
    movies["item_id"] = movies["item_id"].astype(int)

    all_genres = sorted({g for gs in movies["genres"].str.split("|") for g in gs if g != "(no genres listed)"})
    genre_to_idx = {g: i for i, g in enumerate(all_genres)}
    primary_genre = movies["genres"].str.split("|").str[0].replace("(no genres listed)", "Other")
    movies["category_id"] = primary_genre.map(lambda g: genre_to_idx.get(g, 0))
    movies["features"] = movies["genres"].apply(lambda g: _genre_vector(g, genre_to_idx))

    movies["year"] = movies["title"].apply(_extract_year)
    if links is not None:
        links = links[links["movieId"].isin(item_map.keys())].copy()
        links["item_id"] = links["movieId"].map(item_map).astype(int)
        tmdb = links.set_index("item_id")["tmdbId"].to_dict()
        movies["tmdb_id"] = movies["item_id"].map(tmdb)
    else:
        movies["tmdb_id"] = None

    user_stats = ratings.groupby("user_id").agg(
        avg_rating=("rating", "mean"),
        num_ratings=("rating", "count"),
    )
    users = pd.DataFrame({"user_id": sorted(user_map.values())})
    users = users.merge(user_stats, on="user_id", how="left")
    users["features"] = users.apply(
        lambda r: [
            float(r["avg_rating"]) / 5.0,
            min(float(r["num_ratings"]) / 200.0, 1.0),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        axis=1,
    )

    items = movies[["item_id", "category_id", "features", "title", "genres", "year", "tmdb_id"]].copy()
    interactions = ratings[["user_id", "item_id", "timestamp", "rating"]].sort_values(
        ["user_id", "timestamp"]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    users[["user_id", "features"]].to_parquet(output_dir / "users.parquet", index=False)
    items.to_parquet(output_dir / "items.parquet", index=False)
    interactions.to_parquet(output_dir / "interactions.parquet", index=False)

    meta = {
        "dataset": "MovieLens Latest Small",
        "source_url": "https://grouplens.org/datasets/movielens/latest/",
        "domain": "movies",
        "item_label": "movie",
        "action_label": "rated 4+ stars",
        "num_users": int(users["user_id"].nunique()),
        "num_items": int(items["item_id"].nunique()),
        "num_interactions": int(len(interactions)),
        "num_genres": len(all_genres),
    }
    (output_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2))

    num_categories = int(items["category_id"].max()) + 1
    config = {
        "embedding_dim": 64,
        "num_users": meta["num_users"],
        "num_items": meta["num_items"],
        "num_categories": max(num_categories, len(all_genres)),
        "max_history_len": 50,
        "user_feature_dim": 8,
        "item_feature_dim": 16,
        "training": {
            "batch_size": 256,
            "epochs": 5,
            "learning_rate": 0.001,
            "temperature": 0.07,
            "num_hard_negatives": 32,
            "device": "cpu",
        },
        "retrieval": {
            "top_k": 200,
            "faiss_nlist": 256,
            "faiss_nprobe": 16,
            "index_path": "artifacts/faiss.index",
            "item_embeddings_path": "artifacts/item_embeddings.npy",
            "item_ids_path": "artifacts/item_ids.npy",
        },
        "ranking": {"model_path": "artifacts/reranker.pt", "top_k": 20},
        "serving": {
            "host": "0.0.0.0",
            "port": 8001,
            "retrieval_timeout_ms": 200,
            "ranking_timeout_ms": 150,
            "cache_ttl_seconds": 3600,
            "fallback_item_ids": list(range(min(10, meta["num_items"]))),
        },
        "redis": {"url": "redis://localhost:6379/0", "enabled": True},
        "mlflow": {
            "tracking_uri": "file:./mlruns",
            "experiment_name": "movielens-two-stage-recsys",
        },
        "paths": {
            "two_tower_checkpoint": "artifacts/two_tower.pt",
            "data_dir": "data/processed",
        },
    }
    config_out.parent.mkdir(parents=True, exist_ok=True)
    with open(config_out, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"Wrote {meta['num_users']} users, {meta['num_items']} movies, {meta['num_interactions']} ratings")
    print(f"Parquet → {output_dir}")
    print(f"Config  → {config_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MovieLens for two-stage recsys")
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--config", default="configs/movielens.yaml")
    parser.add_argument("--min-ratings-per-user", type=int, default=10)
    parser.add_argument("--max-users", type=int, default=None, help="Cap users for faster training")
    parser.add_argument("--max-items", type=int, default=None, help="Cap movies by popularity")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    prepare(
        root / args.output,
        root / args.config,
        min_ratings_per_user=args.min_ratings_per_user,
        max_users=args.max_users,
        max_items=args.max_items,
    )


if __name__ == "__main__":
    main()
