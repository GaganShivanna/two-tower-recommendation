from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


class CatalogService:
    """Read-only access to users, items, and interaction history for the demo UI."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self._items: pd.DataFrame | None = None
        self._users: pd.DataFrame | None = None
        self._interactions: pd.DataFrame | None = None
        self._histories: dict[int, list[int]] | None = None

    @classmethod
    def from_config(cls, data_dir: Path) -> CatalogService | None:
        if not (data_dir / "items.parquet").exists():
            return None
        return cls(data_dir)

    def _load(self) -> None:
        if self._items is not None:
            return
        self._items = pd.read_parquet(self.data_dir / "items.parquet")
        self._users = pd.read_parquet(self.data_dir / "users.parquet")
        self._interactions = pd.read_parquet(self.data_dir / "interactions.parquet")
        grouped = (
            self._interactions.sort_values("timestamp")
            .groupby("user_id")["item_id"]
            .apply(lambda xs: [int(x) for x in xs.tolist()])
        )
        self._histories = {int(k): v for k, v in grouped.to_dict().items()}

    def list_users(self, limit: int = 50, offset: int = 0) -> list[dict]:
        self._load()
        assert self._users is not None and self._histories is not None
        rows = self._users.sort_values("user_id").iloc[offset : offset + limit]
        return [
            {
                "user_id": int(row.user_id),
                "history_len": len(self._histories.get(int(row.user_id), [])),
            }
            for row in rows.itertuples()
        ]

    def get_user(self, user_id: int) -> dict | None:
        self._load()
        assert self._users is not None and self._histories is not None
        matching = self._users[self._users["user_id"] == user_id]
        if matching.empty and user_id not in self._histories:
            return None
        history = self._histories.get(user_id, [])
        return {
            "user_id": user_id,
            "history_ids": history,
            "history_len": len(history),
        }

    def _item_record(self, row: pd.Series) -> dict:
        title = row["title"] if "title" in row.index and pd.notna(row["title"]) else f"Item #{int(row['item_id'])}"
        record = {
            "item_id": int(row["item_id"]),
            "category_id": int(row["category_id"]),
            "title": str(title),
        }
        if "genres" in row.index and pd.notna(row["genres"]):
            record["genres"] = str(row["genres"])
        if "year" in row.index and pd.notna(row["year"]):
            record["year"] = int(row["year"])
        if "tmdb_id" in row.index and pd.notna(row.get("tmdb_id")):
            record["tmdb_id"] = int(row["tmdb_id"])
        return record

    def search_items(self, query: str, limit: int = 20) -> list[dict]:
        self._load()
        assert self._items is not None
        q = query.lower().strip()
        if not q:
            return []
        mask = self._items["title"].str.lower().str.contains(q, na=False, regex=False)
        hits = self._items[mask].head(limit)
        return [self._item_record(row) for _, row in hits.iterrows()]

    def get_onboarding_options(self) -> dict:
        return {
            "moods": [
                {"id": "thrilling", "label": "Thrilling", "description": "Action, suspense, edge-of-your-seat"},
                {"id": "emotional", "label": "Emotional", "description": "Drama, romance, heartfelt stories"},
                {"id": "funny", "label": "Funny", "description": "Comedy and light-hearted picks"},
                {"id": "thought-provoking", "label": "Thought-provoking", "description": "Sci-fi, mystery, deep themes"},
            ],
            "eras": [
                {"id": "classic", "label": "Classic", "description": "Films before 2000"},
                {"id": "modern", "label": "Modern", "description": "Films from 2000 onward"},
                {"id": "no_preference", "label": "No preference", "description": "Any era works for me"},
            ],
        }

    def get_items(self, item_ids: list[int]) -> list[dict]:
        self._load()
        assert self._items is not None
        indexed = self._items.set_index("item_id", drop=False)
        results: list[dict] = []
        for item_id in item_ids:
            if item_id not in indexed.index:
                continue
            row = indexed.loc[item_id]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            results.append(self._item_record(row))
        return results

    def sample_items(self, limit: int = 12) -> list[dict]:
        self._load()
        assert self._items is not None
        sample = self._items.sample(min(limit, len(self._items)), random_state=42)
        return [self._item_record(row) for _, row in sample.iterrows()]

    def get_meta(self) -> dict:
        meta_path = self.data_dir / "dataset_meta.json"
        if meta_path.exists():
            return json.loads(meta_path.read_text())
        self._load()
        assert self._users is not None and self._items is not None and self._interactions is not None
        return {
            "dataset": "Synthetic catalog",
            "domain": "products",
            "item_label": "product",
            "action_label": "interacted",
            "num_users": len(self._users),
            "num_items": len(self._items),
            "num_interactions": len(self._interactions),
        }
