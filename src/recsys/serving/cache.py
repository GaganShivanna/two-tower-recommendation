from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


class EmbeddingCache:
    """Redis-backed cache for user embeddings and recommendation responses."""

    def __init__(self, redis_url: str, ttl_seconds: int, enabled: bool = True):
        self.ttl = ttl_seconds
        self.enabled = enabled
        self._client = None
        if enabled:
            try:
                import redis

                self._client = redis.from_url(redis_url, decode_responses=True)
                self._client.ping()
            except Exception as e:
                logger.warning("Redis unavailable, cache disabled: %s", e)
                self.enabled = False

    def _key(self, prefix: str, user_id: int, session_id: str | None) -> str:
        sid = session_id or "default"
        return f"recsys:{prefix}:{user_id}:{sid}"

    def get_user_embedding(self, user_id: int, session_id: str | None = None) -> list[float] | None:
        if not self.enabled or not self._client:
            return None
        raw = self._client.get(self._key("emb", user_id, session_id))
        return json.loads(raw) if raw else None

    def set_user_embedding(
        self, user_id: int, embedding: list[float], session_id: str | None = None
    ) -> None:
        if not self.enabled or not self._client:
            return
        self._client.setex(
            self._key("emb", user_id, session_id),
            self.ttl,
            json.dumps(embedding),
        )

    def get_recommendations(self, cache_key: str) -> dict[str, Any] | None:
        if not self.enabled or not self._client:
            return None
        raw = self._client.get(f"recsys:rec:{cache_key}")
        return json.loads(raw) if raw else None

    def set_recommendations(self, cache_key: str, payload: dict[str, Any]) -> None:
        if not self.enabled or not self._client:
            return
        self._client.setex(
            f"recsys:rec:{cache_key}",
            self.ttl,
            json.dumps(payload),
        )

    # Legacy helpers (user_id + session_id)
    def get_recommendations_legacy(self, user_id: int, session_id: str | None = None) -> dict[str, Any] | None:
        sid = session_id or "default"
        return self.get_recommendations(f"{user_id}:{sid}")

    def set_recommendations_legacy(
        self, user_id: int, payload: dict[str, Any], session_id: str | None = None
    ) -> None:
        sid = session_id or "default"
        self.set_recommendations(f"{user_id}:{sid}", payload)
