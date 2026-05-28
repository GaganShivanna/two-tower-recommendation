from __future__ import annotations

import torch
import torch.nn.functional as F


def info_nce_loss(
    query: torch.Tensor,
    positive: torch.Tensor,
    negatives: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    InfoNCE contrastive loss.

    Args:
        query: (B, D) L2-normalized user embeddings
        positive: (B, D) L2-normalized positive item embeddings
        negatives: (B, N, D) L2-normalized negative item embeddings
    """
    pos_logits = (query * positive).sum(dim=-1, keepdim=True) / temperature
    neg_logits = torch.bmm(negatives, query.unsqueeze(-1)).squeeze(-1) / temperature
    logits = torch.cat([pos_logits, neg_logits], dim=1)
    labels = torch.zeros(query.size(0), dtype=torch.long, device=query.device)
    return F.cross_entropy(logits, labels)


def mine_hard_negatives(
    query: torch.Tensor,
    candidate_embeddings: torch.Tensor,
    positive_indices: torch.Tensor,
    num_hard: int,
) -> torch.Tensor:
    """
    Select hard negatives via in-batch / candidate similarity (highest dot product).

    Args:
        query: (B, D)
        candidate_embeddings: (M, D) pool of item embeddings (e.g. batch items)
        positive_indices: (B,) index of positive in candidate pool (-1 if not in pool)
        num_hard: number of hard negatives per query
    """
    scores = query @ candidate_embeddings.T
    batch_size = query.size(0)
    hard_list = []
    for i in range(batch_size):
        row = scores[i].clone()
        if positive_indices[i] >= 0:
            row[positive_indices[i]] = float("-inf")
        k = min(num_hard, row.size(0) - 1)
        _, idx = torch.topk(row, k=k)
        hard_list.append(candidate_embeddings[idx])
    max_n = max(h.size(0) for h in hard_list)
    dim = query.size(-1)
    padded = torch.zeros(batch_size, max_n, dim, device=query.device)
    for i, h in enumerate(hard_list):
        padded[i, : h.size(0)] = h
    return F.normalize(padded, dim=-1)
