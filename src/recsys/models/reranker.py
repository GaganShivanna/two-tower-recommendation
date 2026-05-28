from __future__ import annotations

import torch
import torch.nn as nn


class Reranker(nn.Module):
    """Lightweight MLP reranker using user-item interaction features."""

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def build_rerank_features(
    user_features: torch.Tensor,
    item_features: torch.Tensor,
    retrieval_scores: torch.Tensor,
) -> torch.Tensor:
    """Concatenate user, item, and retrieval signals for reranking."""
    user_exp = user_features.unsqueeze(1).expand(-1, item_features.size(1), -1)
    scores = retrieval_scores.unsqueeze(-1)
    return torch.cat([user_exp, item_features, scores], dim=-1)
