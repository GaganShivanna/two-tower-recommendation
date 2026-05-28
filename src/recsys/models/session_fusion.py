from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SessionFusion(nn.Module):
    """Fuse user-history embedding with mean-pooled session movie embeddings."""

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.proj = nn.Linear(embedding_dim * 2, embedding_dim, bias=False)
        self._init_balanced(embedding_dim)

    def _init_balanced(self, dim: int) -> None:
        with torch.no_grad():
            self.proj.weight.zero_()
            half = 0.5
            self.proj.weight[:, :dim] = torch.eye(dim) * half
            self.proj.weight[:, dim:] = torch.eye(dim) * half

    def forward(
        self,
        user_embedding: torch.Tensor,
        session_embedding: torch.Tensor | None,
    ) -> torch.Tensor:
        if session_embedding is None:
            return F.normalize(user_embedding, dim=-1)
        fused = torch.cat([user_embedding, session_embedding], dim=-1)
        return F.normalize(self.proj(fused), dim=-1)
