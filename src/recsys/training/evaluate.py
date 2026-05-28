from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from recsys.config import load_config
from recsys.serving.app import _batch_from_request
from recsys.serving.schemas import RecommendRequest
from recsys.training.metrics import hit_rate_at_k, ndcg_at_k, recall_at_k


def build_holdout_cases(
    interactions: pd.DataFrame,
    min_history: int = 2,
) -> list[dict]:
    """One eval row per user: history = all but last item, target = last item."""
    cases: list[dict] = []
    grouped = interactions.sort_values("timestamp").groupby("user_id")["item_id"].apply(list)
    for user_id, items in grouped.items():
        if len(items) < min_history:
            continue
        cases.append({
            "user_id": int(user_id),
            "history_ids": [int(i) for i in items[:-1]],
            "target_ids": {int(items[-1])},
        })
    return cases


def evaluate_offline(
    project_root: Path,
    config_path: str = "configs/default.yaml",
    k_values: list[int] | None = None,
    max_users: int | None = None,
) -> dict[str, float]:
    from recsys.ranking.ranking_service import RankingService
    from recsys.retrieval.retrieval_service import RetrievalService

    cfg = load_config(config_path, str(project_root))
    data_dir = project_root / cfg.paths.data_dir
    interactions = pd.read_parquet(data_dir / "interactions.parquet")
    cases = build_holdout_cases(interactions)
    if max_users is not None:
        cases = cases[:max_users]

    retrieval = RetrievalService.from_artifacts(cfg, project_root)
    ranking = RankingService.from_artifacts(cfg, project_root)
    k_values = k_values or [10, 20]
    max_k = max(k_values)
    totals: dict[str, float] = {}

    for case in cases:
        req = RecommendRequest(user_id=case["user_id"], history_ids=case["history_ids"])
        batch = _batch_from_request(req, cfg.max_history_len, cfg.user_feature_dim)
        emb = retrieval.encode_user_sync(batch)
        candidate_ids, retrieval_scores = retrieval.retrieve_sync(emb, cfg.retrieval.top_k)
        ranked = ranking.rank_sync(
            case["user_id"],
            candidate_ids,
            retrieval_scores,
            top_k=max_k,
        )
        recommended = [item_id for item_id, _ in ranked]
        relevant = case["target_ids"]

        for k in k_values:
            totals[f"recall@{k}"] = totals.get(f"recall@{k}", 0.0) + recall_at_k(recommended, relevant, k)
            totals[f"hit_rate@{k}"] = totals.get(f"hit_rate@{k}", 0.0) + hit_rate_at_k(recommended, relevant, k)
            totals[f"ndcg@{k}"] = totals.get(f"ndcg@{k}", 0.0) + ndcg_at_k(recommended, relevant, k)

    n = max(len(cases), 1)
    return {key: value / n for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline evaluation (hold-out last interaction)")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--max-users", type=int, default=None, help="Limit eval users for quick runs")
    parser.add_argument("--k", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--save", action="store_true", help="Write artifacts/eval_metrics.json")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    metrics = evaluate_offline(root, args.config, k_values=args.k, max_users=args.max_users)
    print("Evaluated on hold-out last interaction per user")
    for name, value in sorted(metrics.items()):
        print(f"  {name}: {value:.4f}")
    if args.save:
        out = root / "artifacts" / "eval_metrics.json"
        out.parent.mkdir(exist_ok=True)
        payload = {
            "metrics": metrics,
            "k_values": args.k,
            "description": "Hold-out last interaction per user (MovieLens)",
        }
        out.write_text(json.dumps(payload, indent=2))
        print(f"Saved → {out}")


if __name__ == "__main__":
    main()
