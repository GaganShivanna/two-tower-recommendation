from __future__ import annotations

from pathlib import Path

import pandas as pd

from recsys.config import AppConfig


def sync_config_from_data(cfg: AppConfig, data_dir: Path) -> AppConfig:
    """Align embedding table sizes with actual parquet IDs (0 .. n-1)."""
    users = pd.read_parquet(data_dir / "users.parquet")
    items = pd.read_parquet(data_dir / "items.parquet")
    cfg.num_users = int(users["user_id"].max()) + 1
    cfg.num_items = int(items["item_id"].max()) + 1
    cfg.num_categories = max(int(items["category_id"].max()) + 1, cfg.num_categories)
    return cfg
