# Two-Stage Recommendation System

Production-style personalized movie recommendations using **neural retrieval** (two-tower + FAISS ANN) and **lightweight reranking**, with FastAPI serving, Redis caching, PySpark preprocessing, MLflow tracking, and Prometheus/Grafana monitoring.

## Architecture

```mermaid
flowchart TB
    client["Web UI or API client"] --> api["FastAPI"]
    api <-->|"cached responses"| redis[("Redis")]
    api -.->|"/metrics"| monitoring["Prometheus<br/>and Grafana"]
    api --> session
    subgraph engine["Recommendation engine"]
        session["Session recommender<br/>history, recent picks,<br/>mood and era"]
        session --> tower["User tower<br/>plus session fusion"]
        tower --> faiss[("FAISS index<br/>nearest movies")]
        faiss --> reranker["MLP reranker"]
        reranker --> rules["Preference boost,<br/>drop seen, mix genres"]
    end

    classDef own fill:#dbeafe,stroke:#2563eb,color:#0f172a
    classDef other fill:#f1f5f9,stroke:#64748b,color:#0f172a
    class session,tower,faiss,reranker,rules own
    class client,api,redis,monitoring other
    style engine fill:transparent,stroke:#2563eb
```

Blue is the recommendation engine. New visitors with no history skip the user
tower and reranker: their mood and era search the index directly. If the models
aren't loaded, the API returns a fixed fallback list.

### Training pipeline

```mermaid
flowchart TB
    data["MovieLens ratings<br/>or generated sample data"] --> train["Train two towers<br/>InfoNCE, hard negatives"]
    train --> items["Encode every movie"] --> index["Build FAISS index"]
    data --> rerank["Train the reranker"]
    train --> fusion["Train session fusion"]
    index & rerank & fusion --> artifacts[("artifacts/<br/>loaded by the API")]

    classDef own fill:#dbeafe,stroke:#2563eb,color:#0f172a
    classDef other fill:#f1f5f9,stroke:#64748b,color:#0f172a
    class train,items,index,rerank,fusion own
    class data,artifacts other
```

| Stage | Component | Purpose |
|-------|-----------|---------|
| Offline | PySpark pipeline | Clean & aggregate large interaction logs |
| Training | Two-tower + InfoNCE | Contrastive user/item embeddings with hard negatives |
| Indexing | FAISS IVF | Low-latency ANN retrieval at scale |
| Online | Reranker MLP | Rescore top-K with richer features |
| Serving | FastAPI + Redis | Low-latency API with cache reuse & fallbacks |

## Quick Start

```bash
cd two-tower-recommendation
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1. Generate sample data
python scripts/generate_sample_data.py --output data/processed

# 2. Train models, build FAISS index, train reranker
python -m recsys.training.train --project-root .

# 3. Start Redis (optional, speeds up repeat requests) and API
make redis-up
make serve
# Or one command: make serve-with-redis

# 4. Request recommendations
curl -X POST http://localhost:8001/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": 0, "history_ids": [1, 5, 12, 3]}'

# 5. Open the demo UI in your browser
open http://127.0.0.1:8001
```

## Real data: MovieLens movies

Use the public [MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/) dataset (real viewer ratings):

```bash
make movielens          # download + convert to parquet (~1 min)
make train-movielens    # train on movies (~5–15 min on CPU)
make serve              # uses configs/default.yaml — pass movielens config:
python -m recsys.serving.app --project-root . --config configs/movielens.yaml
```

Or one shot: `USE_MOVIELENS=1 bash scripts/run_local.sh`

## Demo UI

With the API running, open **http://127.0.0.1:8001** for an interactive demo:

- Load a user's interaction history from the catalog
- Run the full retrieval + reranking pipeline
- See ranked product cards with scores

API docs remain at **http://127.0.0.1:8001/docs**.

## Session-aware onboarding

The demo UI walks through three steps before recommending:

1. **Recent watches** (optional) — search and pick 1–3 movies; returning viewers can enter a viewer ID to load MovieLens history
2. **Mood** — thrilling, emotional, funny, or thought-provoking
3. **Era** — classic (pre-2000), modern, or no preference

**How the engine decides:**
- **Skipped recent movies** → mood + era filter/rank the FAISS catalog (fresh start)
- **Selected recent movies** → mean-pool their embeddings, concatenate with history embedding, then retrieve + rerank
- Each result shows a **Why recommended** tag: session context, history, or preference matching
- On the results page, **tap movies you plan to watch** to get a **song playlist** matched to those films (soundtrack lookup + mood/genre seeds)

## Offline evaluation

Measure Recall@K, Hit Rate@K, and NDCG@K on a hold-out set (last interaction per user):

```bash
make eval              # full hold-out eval → artifacts/eval_metrics.json
make eval-quick        # 80 users for a fast sanity check
```

Metrics improve after sufficient training (`make train-movielens`); inspect results via `GET /metrics/eval` or the CLI output from `make eval`.

## Project Layout

```
two-tower-recommendation/
├── configs/default.yaml      # Model & serving configuration
├── src/recsys/
│   ├── models/               # Two-tower, InfoNCE, reranker
│   ├── retrieval/            # FAISS index + retrieval service
│   ├── ranking/              # Reranking service
│   ├── serving/              # FastAPI app, Redis cache, metrics
│   ├── training/             # End-to-end training pipeline
│   └── preprocessing/        # PySpark ETL
├── scripts/                  # Sample data generation
├── monitoring/               # Prometheus & Grafana configs
└── tests/
```

## CineMatch UI (product)

- **Landing** with dataset stats and offline eval metrics when available
- **Onboarding** — recent movies, mood, era; returning viewers load MovieLens history
- **Results** — poster art (TMDB or placeholders), “Why recommended” tags, detail text, shareable links
- **Share** — `share_token` in API responses; open `#results?share=…` or `GET /recommend/decode?token=…`

Optional real posters:

```bash
export TMDB_API_KEY=your_key
make posters
```

## Production Features

- **Hard negative mining** during contrastive training (InfoNCE)
- **Session fusion** training (`train_fusion.py`) for recent-movie blending
- **Genre diversity** and filter-already-seen in session recommender
- **Modular services**: separate retrieval and ranking with timeouts
- **Fallback recommendations** when models are unavailable
- **Redis cache** for embeddings and full recommendation responses
- **API key** (`RECSYS_API_KEY`) and **rate limiting** on `/recommend` (120/min)
- **Hot reload** — `POST /admin/reload` with `X-Api-Key` after retraining
- **Prometheus metrics**: latency histograms, cache hits, fallback counts
- **MLflow** experiment tracking + `make register-model` (optional W&B via `pip install -e '.[wandb]'`)
- **CI** — GitHub Actions runs tests on push (`.github/workflows/ci.yml`)
- **Deploy** — `fly.toml` for Fly.io; `docker compose up` for local stack

## PySpark Preprocessing

```bash
pip install -e ".[spark]"
spark-submit src/recsys/preprocessing/spark_pipeline.py \
  --input data/raw --output data/processed
```

## Docker

```bash
python scripts/generate_sample_data.py
python -m recsys.training.train --project-root .
docker compose up --build
```

- API: http://localhost:8001
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (admin / admin)

## Configuration

Edit `configs/default.yaml` for embedding sizes, FAISS parameters (`nlist`, `nprobe`), retrieval/ranking `top_k`, timeouts, and cache TTL.

Environment variables:

| Variable | Description |
|----------|-------------|
| `RECSYS_CONFIG_PATH` | Path to YAML config |
| `RECSYS_PROJECT_ROOT` | Project root for artifacts |
| `RECSYS_API_KEY` | Optional API key for `/admin/reload` and protected routes |
| `TMDB_API_KEY` | Optional TMDB poster images |
| `KMP_DUPLICATE_LIB_OK` | Set `TRUE` on macOS when using PyTorch + FAISS |
| `REDIS_URL` | Redis for recommendation cache |

### API endpoints (beyond `/recommend`)

| Endpoint | Purpose |
|----------|---------|
| `GET /catalog/*` | Users, items, search, onboarding options |
| `GET /metrics/eval` | Offline eval JSON from `artifacts/eval_metrics.json` |
| `GET /recommend/decode?token=` | Decode a shared watchlist token |
| `POST /admin/reload` | Reload models from disk (requires API key if set) |

## Notes

- On **macOS**, FAISS can conflict with PyTorch’s OpenMP runtime. The project uses a flat FAISS index for catalogs under 1000 items. If you see crashes at import/search time, run training/serving in Docker or set `KMP_DUPLICATE_LIB_OK=TRUE`.
- FAISS integration tests are skipped on macOS; other tests cover models, dataset, and API logic.

## License

MIT
