import torch

from recsys.models.two_tower import TwoTowerModel


def _config():
    return {
        "num_users": 100,
        "num_items": 500,
        "num_categories": 20,
        "embedding_dim": 32,
        "max_history_len": 10,
        "user_feature_dim": 8,
        "item_feature_dim": 16,
    }


def test_two_tower_forward_and_training_step():
    cfg = _config()
    model = TwoTowerModel(cfg)
    b = 4
    batch = {
        "user_ids": torch.randint(0, cfg["num_users"], (b,)),
        "history_ids": torch.randint(0, cfg["num_items"] + 1, (b, cfg["max_history_len"])),
        "history_len": torch.randint(1, cfg["max_history_len"], (b,)),
        "user_features": torch.randn(b, cfg["user_feature_dim"]),
        "pos_item_ids": torch.randint(0, cfg["num_items"], (b,)),
        "pos_category_ids": torch.randint(0, cfg["num_categories"], (b,)),
        "pos_item_features": torch.randn(b, cfg["item_feature_dim"]),
        "neg_item_ids": torch.randint(0, cfg["num_items"], (b,)),
        "neg_category_ids": torch.randint(0, cfg["num_categories"], (b,)),
        "neg_item_features": torch.randn(b, cfg["item_feature_dim"]),
    }
    loss = model.training_step(batch, temperature=0.07, num_hard_negatives=8)
    assert loss.ndim == 0
    user_emb = model.encode_user(
        batch["user_ids"], batch["history_ids"], batch["history_len"], batch["user_features"]
    )
    assert user_emb.shape == (b, cfg["embedding_dim"])
