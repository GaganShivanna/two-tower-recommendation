from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from recsys.models.losses import info_nce_loss, mine_hard_negatives


class HistoryEncoder(nn.Module):
    """Encode variable-length interaction history into a fixed embedding."""

    def __init__(self, num_items: int, embedding_dim: int, max_len: int):
        super().__init__()
        self.item_emb = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, embedding_dim)
        self.max_len = max_len
        self.gru = nn.GRU(embedding_dim, embedding_dim, batch_first=True)

    def forward(self, history_ids: torch.Tensor, history_len: torch.Tensor) -> torch.Tensor:
        # history_ids: (B, L), history_len: (B,)
        b, seq_len = history_ids.shape
        positions = torch.arange(seq_len, device=history_ids.device).unsqueeze(0).expand(b, -1)
        x = self.item_emb(history_ids) + self.pos_emb(positions)
        packed_lens = history_len.clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            x, packed_lens, batch_first=True, enforce_sorted=False
        )
        _, hidden = self.gru(packed)
        return hidden.squeeze(0)


class UserTower(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int,
        max_history_len: int,
        user_feature_dim: int,
    ):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, embedding_dim)
        self.history_encoder = HistoryEncoder(num_items, embedding_dim, max_history_len)
        self.feature_proj = nn.Linear(user_feature_dim, embedding_dim)
        self.out = nn.Linear(embedding_dim * 2, embedding_dim)

    def forward(
        self,
        user_ids: torch.Tensor,
        history_ids: torch.Tensor,
        history_len: torch.Tensor,
        user_features: torch.Tensor,
    ) -> torch.Tensor:
        u = self.user_emb(user_ids)
        h = self.history_encoder(history_ids, history_len)
        f = self.feature_proj(user_features)
        x = torch.cat([u + h, f], dim=-1)
        return F.normalize(self.out(x), dim=-1)


class ItemTower(nn.Module):
    def __init__(
        self,
        num_items: int,
        num_categories: int,
        embedding_dim: int,
        item_feature_dim: int,
    ):
        super().__init__()
        self.item_emb = nn.Embedding(num_items, embedding_dim)
        self.category_emb = nn.Embedding(num_categories, embedding_dim // 2)
        self.feature_proj = nn.Linear(item_feature_dim, embedding_dim)
        self.out = nn.Linear(embedding_dim + embedding_dim // 2, embedding_dim)

    def forward(
        self,
        item_ids: torch.Tensor,
        category_ids: torch.Tensor,
        item_features: torch.Tensor,
    ) -> torch.Tensor:
        i = self.item_emb(item_ids)
        c = self.category_emb(category_ids)
        f = self.feature_proj(item_features)
        x = torch.cat([i + f, c], dim=-1)
        return F.normalize(self.out(x), dim=-1)


class TwoTowerModel(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.user_tower = UserTower(
            num_users=config["num_users"],
            num_items=config["num_items"],
            embedding_dim=config["embedding_dim"],
            max_history_len=config["max_history_len"],
            user_feature_dim=config["user_feature_dim"],
        )
        self.item_tower = ItemTower(
            num_items=config["num_items"],
            num_categories=config["num_categories"],
            embedding_dim=config["embedding_dim"],
            item_feature_dim=config["item_feature_dim"],
        )

    def encode_user(
        self,
        user_ids: torch.Tensor,
        history_ids: torch.Tensor,
        history_len: torch.Tensor,
        user_features: torch.Tensor,
    ) -> torch.Tensor:
        return self.user_tower(user_ids, history_ids, history_len, user_features)

    def encode_item(
        self,
        item_ids: torch.Tensor,
        category_ids: torch.Tensor,
        item_features: torch.Tensor,
    ) -> torch.Tensor:
        return self.item_tower(item_ids, category_ids, item_features)

    def training_step(
        self,
        batch: dict[str, torch.Tensor],
        temperature: float,
        num_hard_negatives: int,
    ) -> torch.Tensor:
        user_emb = self.encode_user(
            batch["user_ids"],
            batch["history_ids"],
            batch["history_len"],
            batch["user_features"],
        )
        pos_emb = self.encode_item(
            batch["pos_item_ids"],
            batch["pos_category_ids"],
            batch["pos_item_features"],
        )
        neg_emb = self.encode_item(
            batch["neg_item_ids"],
            batch["neg_category_ids"],
            batch["neg_item_features"],
        )
        pool = torch.cat([pos_emb, neg_emb], dim=0)
        pos_in_pool = torch.arange(user_emb.size(0), device=user_emb.device)
        hard_negs = mine_hard_negatives(user_emb, pool, pos_in_pool, num_hard_negatives)
        return info_nce_loss(user_emb, pos_emb, hard_negs, temperature)
