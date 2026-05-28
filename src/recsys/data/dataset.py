from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class InteractionDataset(Dataset):
    def __init__(
        self,
        interactions_path: Path,
        items_path: Path,
        users_path: Path,
        max_history_len: int,
    ):
        self.interactions = pd.read_parquet(interactions_path)
        self.items = pd.read_parquet(items_path).set_index("item_id")
        self.users = pd.read_parquet(users_path).set_index("user_id")
        self.max_history_len = max_history_len
        self._build_histories()

    def _build_histories(self) -> None:
        grouped = (
            self.interactions.sort_values("timestamp")
            .groupby("user_id")["item_id"]
            .apply(list)
        )
        self.histories: dict[int, list[int]] = grouped.to_dict()

    def __len__(self) -> int:
        return len(self.interactions)

    def _pad_history(self, items: list[int], exclude_last: bool = True) -> tuple[list[int], int]:
        hist = items[:-1] if exclude_last and len(items) > 1 else items
        hist = hist[-self.max_history_len :]
        length = len(hist)
        # Shift by +1 so 0 remains padding in HistoryEncoder
        shifted = [int(i) + 1 for i in hist]
        padded = [0] * (self.max_history_len - length) + shifted
        return padded, length

    def __getitem__(self, idx: int) -> dict:
        row = self.interactions.iloc[idx]
        user_id = int(row["user_id"])
        item_id = int(row["item_id"])
        hist_items, hist_len = self._pad_history(self.histories[user_id])
        user_row = self.users.loc[user_id]
        item_row = self.items.loc[item_id]
        neg_item_id = int(self.items.sample(1).index[0])

        def item_vec(iid: int) -> tuple:
            ir = self.items.loc[iid]
            if isinstance(ir, pd.DataFrame):
                ir = ir.iloc[0]
            return (
                iid,
                int(ir["category_id"]),
                ir["features"].tolist() if isinstance(ir["features"], (list, np.ndarray)) else [0.0] * 16,
            )

        pos = item_vec(item_id)
        neg = item_vec(neg_item_id)
        uf = user_row["features"]
        if not isinstance(uf, (list, np.ndarray)):
            uf = [0.0] * 8

        return {
            "user_id": user_id,
            "history_ids": hist_items,
            "history_len": hist_len,
            "user_features": list(uf),
            "pos_item_id": pos[0],
            "pos_category_id": pos[1],
            "pos_item_features": pos[2],
            "neg_item_id": neg[0],
            "neg_category_id": neg[1],
            "neg_item_features": neg[2],
        }


def collate_batch(samples: list[dict]) -> dict[str, torch.Tensor]:
    return {
        "user_ids": torch.tensor([s["user_id"] for s in samples], dtype=torch.long),
        "history_ids": torch.tensor([s["history_ids"] for s in samples], dtype=torch.long),
        "history_len": torch.tensor([s["history_len"] for s in samples], dtype=torch.long),
        "user_features": torch.tensor([s["user_features"] for s in samples], dtype=torch.float32),
        "pos_item_ids": torch.tensor([s["pos_item_id"] for s in samples], dtype=torch.long),
        "pos_category_ids": torch.tensor([s["pos_category_id"] for s in samples], dtype=torch.long),
        "pos_item_features": torch.tensor([s["pos_item_features"] for s in samples], dtype=torch.float32),
        "neg_item_ids": torch.tensor([s["neg_item_id"] for s in samples], dtype=torch.long),
        "neg_category_ids": torch.tensor([s["neg_category_id"] for s in samples], dtype=torch.long),
        "neg_item_features": torch.tensor([s["neg_item_features"] for s in samples], dtype=torch.float32),
    }
