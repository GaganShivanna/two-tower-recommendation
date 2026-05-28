from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class TrainingConfig(BaseModel):
    batch_size: int = 512
    epochs: int = 5
    learning_rate: float = 0.001
    finetune_learning_rate: float = 0.0002
    temperature: float = 0.07
    num_hard_negatives: int = 32
    reranker_epochs: int = 10
    fusion_epochs: int = 12
    device: str = "cpu"


class RetrievalConfig(BaseModel):
    top_k: int = 200
    faiss_nlist: int = 256
    faiss_nprobe: int = 16
    index_path: str = "artifacts/faiss.index"
    item_embeddings_path: str = "artifacts/item_embeddings.npy"
    item_ids_path: str = "artifacts/item_ids.npy"


class RankingConfig(BaseModel):
    model_path: str = "artifacts/reranker.pt"
    top_k: int = 20


class ServingConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8001
    retrieval_timeout_ms: int = 150
    ranking_timeout_ms: int = 100
    cache_ttl_seconds: int = 3600
    fallback_item_ids: list[int] = Field(default_factory=lambda: list(range(1, 11)))


class RedisConfig(BaseModel):
    url: str = "redis://localhost:6379/0"
    enabled: bool = True


class MLflowConfig(BaseModel):
    tracking_uri: str = "file:./mlruns"
    experiment_name: str = "two-stage-recsys"


class PathsConfig(BaseModel):
    two_tower_checkpoint: str = "artifacts/two_tower.pt"
    data_dir: str = "data/processed"


class AppConfig(BaseModel):
    embedding_dim: int = 64
    num_users: int = 10000
    num_items: int = 50000
    num_categories: int = 100
    max_history_len: int = 50
    user_feature_dim: int = 8
    item_feature_dim: int = 16
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    ranking: RankingConfig = Field(default_factory=RankingConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> AppConfig:
        with open(path) as f:
            raw: dict[str, Any] = yaml.safe_load(f)
        return cls.model_validate(raw)

    def resolve_path(self, relative: str, base: Path | None = None) -> Path:
        root = base or Path.cwd()
        return (root / relative).resolve()


class Settings(BaseSettings):
    model_config = {"env_prefix": "RECSYS_"}
    config_path: str = "configs/default.yaml"
    project_root: str = "."


def load_config(config_path: str | None = None, project_root: str | None = None) -> AppConfig:
    import os

    root = Path(project_root or ".")
    path = config_path or Settings().config_path
    full = root / path if not Path(path).is_absolute() else Path(path)
    cfg = AppConfig.from_yaml(full)
    redis_url = os.environ.get("REDIS_URL", "").strip()
    if redis_url:
        cfg.redis.url = redis_url
    return cfg
