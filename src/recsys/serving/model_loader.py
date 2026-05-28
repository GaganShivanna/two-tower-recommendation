from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch

from recsys.config import AppConfig
from recsys.serving.cache import EmbeddingCache

logger = logging.getLogger(__name__)


def load_services(app_state: Any, root: Path, cfg: AppConfig) -> None:
    from recsys.ranking.ranking_service import RankingService
    from recsys.retrieval.retrieval_service import RetrievalService
    from recsys.serving.session_recommender import SessionRecommender

    retrieval = RetrievalService.from_artifacts(cfg, root)
    ranking = RankingService.from_artifacts(cfg, root)
    items_df = retrieval.items_df
    fusion_ckpt = None
    fusion_path = root / "artifacts" / "session_fusion.pt"
    if fusion_path.exists():
        fusion_ckpt = torch.load(fusion_path, map_location="cpu", weights_only=False)
    elif items_df is not None:
        from recsys.models.session_fusion import SessionFusion

        fusion = SessionFusion(cfg.embedding_dim)
        fusion_ckpt = {"model_state": fusion.state_dict(), "embedding_dim": cfg.embedding_dim}

    app_state.retrieval = retrieval
    app_state.ranking = ranking
    app_state.session_recommender = None
    if items_df is not None:
        app_state.session_recommender = SessionRecommender.from_services(
            cfg, retrieval, ranking, items_df, fusion_ckpt
        )
    app_state.ready = True
    logger.info("Models reloaded from %s", root)


def reload_app_state(app_state: Any) -> None:
    root = Path(app_state.project_root).resolve()
    cfg = app_state.config
    load_services(app_state, root, cfg)
    app_state.cache = EmbeddingCache(
        cfg.redis.url, cfg.serving.cache_ttl_seconds, cfg.redis.enabled
    )
