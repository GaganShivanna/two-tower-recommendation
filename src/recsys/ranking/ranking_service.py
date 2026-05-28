from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from recsys.config import AppConfig
from recsys.models.reranker import Reranker, build_rerank_features


class RankingService:
    """Lightweight reranking over retrieval candidates."""

    def __init__(self, config: AppConfig, model: Reranker, items_df: pd.DataFrame, users_df: pd.DataFrame):
        self.config = config
        self.model = model
        self.items = items_df.set_index("item_id")
        self.users = users_df.set_index("user_id")
        self._executor = ThreadPoolExecutor(max_workers=4)
        self.model.eval()
        self.input_dim = config.user_feature_dim + config.item_feature_dim + 1

    @classmethod
    def from_artifacts(cls, config: AppConfig, project_root: Path) -> RankingService:
        data_dir = project_root / config.paths.data_dir
        items_df = pd.read_parquet(data_dir / "items.parquet")
        users_df = pd.read_parquet(data_dir / "users.parquet")
        input_dim = config.user_feature_dim + config.item_feature_dim + 1
        model = Reranker(input_dim=input_dim)
        ckpt = torch.load(project_root / config.ranking.model_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        return cls(config, model, items_df, users_df)

    def _item_features_batch(self, item_ids: list[int]) -> np.ndarray:
        rows = []
        for iid in item_ids:
            row = self.items.loc[iid]
            feat = row["features"]
            if not isinstance(feat, (list, np.ndarray)):
                feat = [0.0] * self.config.item_feature_dim
            rows.append(list(feat))
        return np.array(rows, dtype=np.float32)

    def rank_sync(
        self,
        user_id: int,
        candidate_ids: list[int],
        retrieval_scores: list[float],
        top_k: int | None = None,
    ) -> list[tuple[int, float]]:
        k = top_k or self.config.ranking.top_k
        user_row = self.users.loc[user_id]
        uf = user_row["features"]
        if not isinstance(uf, (list, np.ndarray)):
            uf = [0.0] * self.config.user_feature_dim
        user_feat = torch.tensor([list(uf)], dtype=torch.float32)
        item_feat = torch.tensor(
            self._item_features_batch(candidate_ids), dtype=torch.float32
        ).unsqueeze(0)
        ret_scores = torch.tensor([retrieval_scores], dtype=torch.float32)
        features = build_rerank_features(user_feat, item_feat, ret_scores)
        with torch.no_grad():
            scores = self.model(features).squeeze(0).numpy()
        ranked = sorted(zip(candidate_ids, scores.tolist()), key=lambda x: x[1], reverse=True)
        return ranked[:k]

    async def rank(
        self,
        user_id: int,
        candidate_ids: list[int],
        retrieval_scores: list[float],
        timeout_ms: int,
        top_k: int | None = None,
    ) -> list[tuple[int, float]]:
        loop = asyncio.get_event_loop()
        try:
            return await asyncio.wait_for(
                loop.run_in_executor(
                    self._executor,
                    lambda: self.rank_sync(user_id, candidate_ids, retrieval_scores, top_k),
                ),
                timeout=timeout_ms / 1000.0,
            )
        except asyncio.TimeoutError as e:
            raise TimeoutError(f"Ranking exceeded {timeout_ms}ms") from e
