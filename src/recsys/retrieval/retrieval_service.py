from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from recsys.config import AppConfig
from recsys.models.two_tower import TwoTowerModel
from recsys.retrieval.faiss_index import FaissRetriever
from recsys.serving.preferences import MOOD_GENRES, parse_genres


class RetrievalService:
    """Modular retrieval service wrapping two-tower encoding + FAISS ANN search."""

    def __init__(
        self,
        config: AppConfig,
        model: TwoTowerModel,
        retriever: FaissRetriever,
        items_df: pd.DataFrame | None = None,
    ):
        self.config = config
        self.model = model
        self.retriever = retriever
        self.items_df = items_df
        self._executor = ThreadPoolExecutor(max_workers=4)
        self.model.eval()
        self._mood_centroids: dict[str, np.ndarray] = {}

    @classmethod
    def from_artifacts(cls, config: AppConfig, project_root: Path) -> RetrievalService:
        root = project_root
        ckpt = torch.load(root / config.paths.two_tower_checkpoint, map_location="cpu", weights_only=False)
        model_cfg = ckpt["config"]
        model = TwoTowerModel(model_cfg)
        model.load_state_dict(ckpt["model_state"])
        retriever = FaissRetriever(
            embedding_dim=model_cfg["embedding_dim"],
            nlist=config.retrieval.faiss_nlist,
            nprobe=config.retrieval.faiss_nprobe,
        )
        retriever.load(
            root / config.retrieval.index_path,
            root / config.retrieval.item_ids_path,
        )
        items_df = None
        data_dir = root / config.paths.data_dir
        items_path = data_dir / "items.parquet"
        if items_path.exists():
            items_df = pd.read_parquet(items_path)
        return cls(config, model, retriever, items_df)

    def encode_user_sync(self, batch: dict[str, torch.Tensor]) -> np.ndarray:
        with torch.no_grad():
            emb = self.model.encode_user(
                batch["user_ids"],
                batch["history_ids"],
                batch["history_len"],
                batch["user_features"],
            )
        return emb.numpy().astype(np.float32)

    def encode_items_sync(self, item_ids: list[int]) -> np.ndarray | None:
        if not item_ids or self.items_df is None:
            return None
        items = self.items_df.set_index("item_id")
        ids, cats, feats = [], [], []
        for iid in item_ids:
            if iid not in items.index:
                continue
            row = items.loc[iid]
            ids.append(int(iid))
            cats.append(int(row["category_id"]))
            f = row["features"]
            feats.append(list(f) if isinstance(f, (list, np.ndarray)) else [0.0] * self.config.item_feature_dim)
        if not ids:
            return None
        with torch.no_grad():
            emb = self.model.encode_item(
                torch.tensor(ids, dtype=torch.long),
                torch.tensor(cats, dtype=torch.long),
                torch.tensor(np.stack(feats), dtype=torch.float32),
            )
        return emb.numpy().astype(np.float32)

    def mood_centroid_embedding(self, mood: str | None) -> np.ndarray:
        if mood and mood in self._mood_centroids:
            return self._mood_centroids[mood]
        if self.items_df is None or not mood or mood not in MOOD_GENRES:
            neutral = np.zeros((1, self.config.embedding_dim), dtype=np.float32)
            return neutral

        target = set(MOOD_GENRES[mood])
        matching_ids = []
        for _, row in self.items_df.iterrows():
            if parse_genres(str(row.get("genres", ""))) & target:
                matching_ids.append(int(row["item_id"]))
        if not matching_ids:
            neutral = np.zeros((1, self.config.embedding_dim), dtype=np.float32)
            return neutral

        sample = matching_ids[:500]
        embs = self.encode_items_sync(sample)
        if embs is None or len(embs) == 0:
            neutral = np.zeros((1, self.config.embedding_dim), dtype=np.float32)
            return neutral
        centroid = np.mean(embs, axis=0, keepdims=True).astype(np.float32)
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm
        self._mood_centroids[mood] = centroid
        return centroid

    def retrieve_sync(self, user_embedding: np.ndarray, top_k: int | None = None) -> tuple[list[int], list[float]]:
        k = top_k or self.config.retrieval.top_k
        scores, item_ids = self.retriever.search(user_embedding.reshape(1, -1), k)
        return item_ids[0].tolist(), scores[0].tolist()

    def retrieve_with_embedding_sync(
        self, query_embedding: np.ndarray, top_k: int | None = None
    ) -> tuple[list[int], list[float]]:
        return self.retrieve_sync(query_embedding, top_k)

    async def retrieve(
        self,
        batch: dict[str, torch.Tensor],
        timeout_ms: int,
        top_k: int | None = None,
    ) -> tuple[list[int], list[float]]:
        loop = asyncio.get_event_loop()

        def _run() -> tuple[list[int], list[float]]:
            emb = self.encode_user_sync(batch)
            return self.retrieve_sync(emb, top_k)

        try:
            return await asyncio.wait_for(
                loop.run_in_executor(self._executor, _run),
                timeout=timeout_ms / 1000.0,
            )
        except asyncio.TimeoutError as e:
            raise TimeoutError(f"Retrieval exceeded {timeout_ms}ms") from e
