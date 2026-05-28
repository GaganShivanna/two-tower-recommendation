from __future__ import annotations

import base64
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from recsys.config import load_config
from recsys.serving.catalog import CatalogService
from recsys.serving.middleware import APIKeyMiddleware, RateLimitMiddleware
from recsys.serving.model_loader import load_services, reload_app_state
from recsys.serving.posters import (
    build_poster_svg,
    enrich_items_with_posters,
    load_poster_cache,
    lookup_tmdb_id,
    resolve_poster_url,
)
from recsys.serving.schemas import (
    RecommendItem,
    RecommendRequest,
    RecommendResponse,
    SongItem,
    SongsRequest,
    SongsResponse,
)
from recsys.serving.soundtracks import songs_for_movies
from recsys.serving.cache import EmbeddingCache
from recsys.serving.metrics import (
    CACHE_HITS,
    FALLBACK_COUNT,
    REQUEST_COUNT,
    REQUEST_LATENCY,
    metrics_response,
)

logger = logging.getLogger(__name__)


def _pad_history(history: list[int], max_len: int) -> tuple[list[int], int]:
    length = min(len(history), max_len)
    hist = [int(i) + 1 for i in history[-max_len:]]
    padded = [0] * (max_len - len(hist)) + hist
    return padded, length


def _batch_from_request(req: RecommendRequest, max_len: int, feature_dim: int) -> dict[str, torch.Tensor]:
    hist, hlen = _pad_history(req.history_ids, max_len)
    if req.history_len is not None:
        hlen = req.history_len
    uf = req.user_features or [0.0] * feature_dim
    return {
        "user_ids": torch.tensor([req.user_id], dtype=torch.long),
        "history_ids": torch.tensor([hist], dtype=torch.long),
        "history_len": torch.tensor([hlen], dtype=torch.long),
        "user_features": torch.tensor([uf], dtype=torch.float32),
    }


def _recommendation_cache_key(req: RecommendRequest) -> str:
    return "|".join([
        str(req.user_id),
        req.session_id or "",
        ",".join(str(i) for i in req.session_item_ids),
        req.mood or "",
        req.era or "",
        str(req.fresh_start),
        str(req.top_k or ""),
        ",".join(str(i) for i in req.history_ids[:20]),
    ])


def _encode_share_token(req: RecommendRequest, result_ids: list[int]) -> str:
    payload = {
        "user_id": req.user_id,
        "history_ids": req.history_ids[:20],
        "session_item_ids": req.session_item_ids,
        "mood": req.mood,
        "era": req.era,
        "fresh_start": req.fresh_start,
        "item_ids": result_ids,
    }
    raw = json.dumps(payload, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _build_response(
    app,
    result,
    req: RecommendRequest,
    source: str,
    latency_ms: float,
) -> RecommendResponse:
    root = Path(app.state.project_root)
    data_dir = root / app.state.config.paths.data_dir
    catalog_items = []
    if app.state.catalog and result.item_ids:
        catalog_items = app.state.catalog.get_items(result.item_ids)
        items_df = getattr(app.state.retrieval, "items_df", None) if app.state.retrieval else None
        catalog_items = enrich_items_with_posters(catalog_items, items_df, data_dir)

    by_id = {c["item_id"]: c for c in catalog_items}
    items_out = []
    for i, iid in enumerate(result.item_ids):
        c = by_id.get(iid, {})
        items_out.append(
            RecommendItem(
                item_id=iid,
                score=float(result.scores[i]) if i < len(result.scores) else 0.0,
                reason=result.reasons[i] if i < len(result.reasons) else "preference matching",
                reason_detail=(
                    result.reason_details[i]
                    if i < len(getattr(result, "reason_details", []))
                    else ""
                ),
                poster_url=c.get("poster_url"),
                title=c.get("title", f"Movie #{iid}"),
                genres=c.get("genres", ""),
            )
        )

    return RecommendResponse(
        item_ids=result.item_ids,
        scores=result.scores,
        reasons=result.reasons,
        reason_details=getattr(result, "reason_details", []),
        items=items_out,
        source=source,
        latency_ms=latency_ms,
        share_token=_encode_share_token(req, result.item_ids),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    root = Path(app.state.project_root)
    cfg = load_config(app.state.config_path, str(root))
    app.state.config = cfg
    app.state.cache = EmbeddingCache(
        cfg.redis.url, cfg.serving.cache_ttl_seconds, cfg.redis.enabled
    )
    app.state.ready = False
    try:
        load_services(app.state, root, cfg)
        logger.info("Models loaded successfully")
    except Exception as e:
        logger.error("Failed to load models: %s", e)
        app.state.retrieval = None
        app.state.ranking = None
        app.state.session_recommender = None
        app.state.ready = False
    yield


def app_factory() -> FastAPI:
    """Uvicorn --factory entrypoint."""
    import os

    return create_app(
        os.environ.get("RECSYS_PROJECT_ROOT", "."),
        os.environ.get("RECSYS_CONFIG_PATH", "configs/default.yaml"),
    )


def create_app(project_root: str = ".", config_path: str = "configs/default.yaml") -> FastAPI:
    app = FastAPI(
        title="Two-Stage Recommendation API",
        description="Neural retrieval (two-tower + FAISS) with lightweight reranking",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.project_root = project_root
    app.state.config_path = config_path
    root = Path(project_root).resolve()
    app.state.config = load_config(config_path, str(root))
    app.state.cache = EmbeddingCache(
        app.state.config.redis.url,
        app.state.config.serving.cache_ttl_seconds,
        app.state.config.redis.enabled,
    )
    app.state.ready = False
    app.state.retrieval = None
    app.state.ranking = None
    app.state.catalog = CatalogService.from_config(root / app.state.config.paths.data_dir)

    app.add_middleware(RateLimitMiddleware, max_requests=120, window_seconds=60)
    app.add_middleware(APIKeyMiddleware)

    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    async def demo_ui() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.get("/catalog/users")
    async def list_users(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)) -> list[dict]:
        if not app.state.catalog:
            raise HTTPException(503, "Catalog data not available")
        return app.state.catalog.list_users(limit=limit, offset=offset)

    @app.get("/catalog/users/{user_id}")
    async def get_user(user_id: int) -> dict:
        if not app.state.catalog:
            raise HTTPException(503, "Catalog data not available")
        profile = app.state.catalog.get_user(user_id)
        if profile is None:
            raise HTTPException(404, f"User {user_id} not found")
        return profile

    @app.get("/catalog/items")
    async def get_items(ids: str = Query(..., description="Comma-separated item IDs")) -> list[dict]:
        if not app.state.catalog:
            raise HTTPException(503, "Catalog data not available")
        item_ids = [int(x.strip()) for x in ids.split(",") if x.strip()]
        return app.state.catalog.get_items(item_ids)

    @app.get("/catalog/search")
    async def search_items(q: str = Query(..., min_length=1), limit: int = Query(20, ge=1, le=50)) -> list[dict]:
        if not app.state.catalog:
            raise HTTPException(503, "Catalog data not available")
        return app.state.catalog.search_items(q, limit=limit)

    @app.get("/catalog/onboarding")
    async def onboarding_options() -> dict:
        if not app.state.catalog:
            raise HTTPException(503, "Catalog data not available")
        return app.state.catalog.get_onboarding_options()

    @app.get("/catalog/meta")
    async def catalog_meta() -> dict:
        if not app.state.catalog:
            raise HTTPException(503, "Catalog data not available")
        return app.state.catalog.get_meta()

    @app.get("/posters/{item_id}")
    async def movie_poster(item_id: int) -> Response:
        data_dir = root / app.state.config.paths.data_dir
        cache = load_poster_cache(data_dir)
        cached = cache.get(str(item_id))
        if cached:
            return RedirectResponse(cached, status_code=307)

        title = f"Movie {item_id}"
        if app.state.catalog:
            rows = app.state.catalog.get_items([item_id])
            if rows:
                title = rows[0].get("title", title)

        items_df = getattr(app.state.retrieval, "items_df", None) if app.state.retrieval else None
        tmdb_id = lookup_tmdb_id(item_id, items_df)
        loop = __import__("asyncio").get_event_loop()
        remote = await loop.run_in_executor(
            None,
            lambda: resolve_poster_url(item_id, title, data_dir, tmdb_id),
        )
        if remote:
            return RedirectResponse(remote, status_code=307)

        svg = build_poster_svg(title, item_id)
        return Response(content=svg, media_type="image/svg+xml")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        cache = getattr(app.state, "cache", None)
        redis_ok = bool(cache and cache.enabled and cache._client)
        return {
            "status": "ok",
            "models_loaded": getattr(app.state, "ready", False),
            "redis_connected": redis_ok,
        }

    @app.get("/metrics")
    async def metrics() -> Response:
        body, content_type = metrics_response()
        return Response(content=body, media_type=content_type)

    @app.get("/metrics/eval")
    async def eval_metrics() -> dict:
        path = root / "artifacts" / "eval_metrics.json"
        if not path.exists():
            return {"status": "not_computed", "message": "Run make eval after training"}
        return json.loads(path.read_text())

    @app.post("/admin/reload")
    async def admin_reload(x_api_key: str | None = Header(default=None)) -> dict:
        expected = __import__("os").environ.get("RECSYS_API_KEY", "").strip()
        if expected and x_api_key != expected:
            raise HTTPException(401, "Unauthorized")
        try:
            reload_app_state(app.state)
            return {"status": "reloaded", "models_loaded": app.state.ready}
        except Exception as e:
            raise HTTPException(500, str(e)) from e

    @app.get("/recommend/decode")
    async def decode_share(token: str = Query(..., alias="token")) -> dict:
        pad = "=" * (-len(token) % 4)
        try:
            raw = base64.urlsafe_b64decode(token + pad)
            return json.loads(raw)
        except Exception as e:
            raise HTTPException(400, "Invalid share token") from e

    def _movies_for_songs_request(req: SongsRequest) -> list[dict]:
        by_id: dict[int, dict] = {}
        if req.movies:
            for m in req.movies:
                by_id[int(m.item_id)] = {
                    "item_id": int(m.item_id),
                    "title": m.title or f"Movie {m.item_id}",
                    "genres": m.genres or "",
                }
        if app.state.catalog:
            for row in app.state.catalog.get_items(req.movie_ids):
                by_id[int(row["item_id"])] = row
        for iid in req.movie_ids:
            if iid not in by_id:
                by_id[iid] = {"item_id": iid, "title": f"Movie {iid}", "genres": ""}
        return [by_id[iid] for iid in req.movie_ids if iid in by_id]

    @app.post("/recommend/songs", response_model=SongsResponse)
    async def recommend_songs(req: SongsRequest) -> SongsResponse:
        start = time.perf_counter()
        movies = _movies_for_songs_request(req)
        if not movies:
            raise HTTPException(400, "No movie_ids provided")
        data_dir = root / app.state.config.paths.data_dir
        loop = __import__("asyncio").get_event_loop()
        raw = await loop.run_in_executor(
            None,
            lambda: songs_for_movies(movies, data_dir, mood=req.mood, use_network=True),
        )
        songs = [SongItem(**s) for s in raw]
        latency_ms = (time.perf_counter() - start) * 1000
        REQUEST_COUNT.labels(endpoint="recommend_songs", status="success").inc()
        return SongsResponse(
            songs=songs,
            movie_ids=[m["item_id"] for m in movies],
            latency_ms=latency_ms,
        )

    @app.post("/recommend", response_model=RecommendResponse)
    async def recommend(req: RecommendRequest) -> RecommendResponse:
        start = time.perf_counter()
        cfg = app.state.config
        cache = app.state.cache
        cache_key = _recommendation_cache_key(req)

        cached = cache.get_recommendations(cache_key)
        if cached:
            CACHE_HITS.labels(cache_type="recommendations").inc()
            REQUEST_COUNT.labels(endpoint="recommend", status="cache_hit").inc()
            from types import SimpleNamespace
            cached_result = SimpleNamespace(
                item_ids=cached["item_ids"],
                scores=cached["scores"],
                reasons=cached.get("reasons", []),
                reason_details=cached.get("reason_details", []),
            )
            return _build_response(
                app, cached_result, req, "cache", (time.perf_counter() - start) * 1000
            )

        if not app.state.ready or not app.state.session_recommender:
            FALLBACK_COUNT.inc()
            REQUEST_COUNT.labels(endpoint="recommend", status="fallback").inc()
            ids = cfg.serving.fallback_item_ids
            return RecommendResponse(
                item_ids=ids,
                scores=[0.0] * len(ids),
                reasons=["preference matching"] * len(ids),
                source="fallback",
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        batch = _batch_from_request(req, cfg.max_history_len, cfg.user_feature_dim)
        top_k = req.top_k or cfg.ranking.top_k
        if req.session_item_ids:
            fresh_start = False
        else:
            fresh_start = bool(req.fresh_start)

        try:
            t0 = time.perf_counter()
            loop = __import__("asyncio").get_event_loop()
            recommender = app.state.session_recommender

            def _run():
                return recommender.recommend(
                    batch,
                    req.history_ids,
                    req.session_item_ids,
                    req.mood,
                    req.era,
                    top_k,
                    fresh_start=fresh_start,
                )

            result = await loop.run_in_executor(None, _run)
            REQUEST_LATENCY.labels(stage="retrieval").observe(time.perf_counter() - t0)
        except Exception as e:
            logger.exception("Session recommendation failed: %s", e)
            FALLBACK_COUNT.inc()
            ids = cfg.serving.fallback_item_ids
            REQUEST_COUNT.labels(endpoint="recommend", status="error").inc()
            return RecommendResponse(
                item_ids=ids,
                scores=[0.0] * len(ids),
                reasons=["preference matching"] * len(ids),
                source="fallback",
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        cache.set_recommendations(
            cache_key,
            {
                "item_ids": result.item_ids,
                "scores": result.scores,
                "reasons": result.reasons,
                "reason_details": result.reason_details,
            },
        )

        latency_ms = (time.perf_counter() - start) * 1000
        REQUEST_COUNT.labels(endpoint="recommend", status="success").inc()
        return _build_response(app, result, req, result.source, latency_ms)

    return app


def main() -> None:
    import argparse
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.environ.get("RECSYS_CONFIG_PATH", "configs/default.yaml"))
    parser.add_argument("--project-root", default=os.environ.get("RECSYS_PROJECT_ROOT", "."))
    args = parser.parse_args()
    cfg = load_config(args.config, args.project_root)
    app = create_app(args.project_root, args.config)
    uvicorn.run(app, host=cfg.serving.host, port=cfg.serving.port)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
