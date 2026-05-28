from pathlib import Path

import pandas as pd

from recsys.data.dataset import InteractionDataset, collate_batch


def _write_mini_dataset(tmp_path: Path) -> Path:
    users = pd.DataFrame({"user_id": [0, 1], "features": [[0.1] * 8, [0.2] * 8]})
    items = pd.DataFrame({
        "item_id": [0, 1, 2],
        "category_id": [0, 1, 0],
        "features": [[0.0] * 16, [0.1] * 16, [0.2] * 16],
    })
    interactions = pd.DataFrame({
        "user_id": [0, 0, 1],
        "item_id": [0, 1, 2],
        "timestamp": [100, 200, 150],
    })
    users.to_parquet(tmp_path / "users.parquet", index=False)
    items.to_parquet(tmp_path / "items.parquet", index=False)
    interactions.to_parquet(tmp_path / "interactions.parquet", index=False)
    return tmp_path


def test_interaction_dataset_and_collate(tmp_path):
    data_dir = _write_mini_dataset(tmp_path)
    ds = InteractionDataset(
        data_dir / "interactions.parquet",
        data_dir / "items.parquet",
        data_dir / "users.parquet",
        max_history_len=5,
    )
    sample = ds[0]
    batch = collate_batch([sample, ds[1]])
    assert batch["user_ids"].shape[0] == 2
    assert batch["history_ids"].shape[1] == 5
