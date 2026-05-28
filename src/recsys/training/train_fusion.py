from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from recsys.config import AppConfig
from recsys.models.session_fusion import SessionFusion
from recsys.models.two_tower import TwoTowerModel


def train_session_fusion(
    cfg: AppConfig,
    model: TwoTowerModel,
    data_dir: Path,
    device: torch.device,
    epochs: int = 8,
    max_samples: int = 8000,
) -> SessionFusion:
    """Train fusion layer: fused(user_history, session_movies) should align with next positive item."""
    interactions = pd.read_parquet(data_dir / "interactions.parquet")
    items = pd.read_parquet(data_dir / "items.parquet").set_index("item_id")
    users = pd.read_parquet(data_dir / "users.parquet").set_index("user_id")

    fusion = SessionFusion(cfg.embedding_dim).to(device)
    optimizer = torch.optim.Adam(fusion.parameters(), lr=1e-3)
    model.eval()
    fusion.train()

    grouped = (
        interactions.sort_values("timestamp")
        .groupby("user_id")
        .agg(item_ids=("item_id", list))
    )

    samples: list[tuple] = []
    for uid, row in grouped.iterrows():
        seq = [int(x) for x in row["item_ids"]]
        if len(seq) < 4:
            continue
        for split in range(2, min(5, len(seq) - 1)):
            history = seq[: split - 1]
            session = seq[split - 1 : split + 2]
            target = seq[split + 2] if split + 2 < len(seq) else seq[-1]
            samples.append((int(uid), history, session, target))
        if len(samples) >= max_samples:
            break

    rng = np.random.default_rng(42)
    rng.shuffle(samples)
    samples = samples[:max_samples]

    def _item_batch(item_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cats, feats = [], []
        for iid in item_ids:
            r = items.loc[iid]
            cats.append(int(r["category_id"]))
            f = r["features"]
            feats.append(list(f) if isinstance(f, (list, np.ndarray)) else [0.0] * cfg.item_feature_dim)
        return (
            torch.tensor(item_ids, dtype=torch.long, device=device),
            torch.tensor(cats, dtype=torch.long, device=device),
            torch.tensor(np.stack(feats), dtype=torch.float32, device=device),
        )

    max_len = cfg.max_history_len
    for epoch in range(epochs):
        total_loss = 0.0
        for uid, hist, session, target in samples:
            hist_ids = [int(i) + 1 for i in hist[-max_len:]]
            padded = [0] * (max_len - len(hist_ids)) + hist_ids
            hlen = len(hist_ids)
            uf = users.loc[uid]["features"]
            if not isinstance(uf, (list, np.ndarray)):
                uf = [0.0] * cfg.user_feature_dim

            with torch.no_grad():
                u_emb = model.encode_user(
                    torch.tensor([uid], device=device),
                    torch.tensor([padded], device=device),
                    torch.tensor([hlen], device=device),
                    torch.tensor([list(uf)], dtype=torch.float32, device=device),
                )
                ids_t, cats_t, feats_t = _item_batch(session[:3])
                s_emb = model.encode_item(ids_t, cats_t, feats_t).mean(dim=0, keepdim=True)
                tid_t, tcat_t, tfeat_t = _item_batch([target])
                t_emb = model.encode_item(tid_t, tcat_t, tfeat_t)

            fused = fusion(u_emb, s_emb)
            loss = 1.0 - F.cosine_similarity(fused, t_emb).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"  Fusion epoch {epoch + 1}/{epochs} loss={total_loss / max(len(samples), 1):.4f}")

    fusion.eval()
    return fusion
