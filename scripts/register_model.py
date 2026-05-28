#!/usr/bin/env python3
"""Register latest artifacts in MLflow model registry."""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
from mlflow.models import infer_signature


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--model-name", default="cinematch-two-stage")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    mlflow.set_tracking_uri(str(root / "mlruns"))

    artifacts = root / "artifacts"
    if not (artifacts / "two_tower.pt").exists():
        raise SystemExit("Train models first: make train-movielens")

    with mlflow.start_run(run_name="model-registry-bundle"):
        for name in ["two_tower.pt", "reranker.pt", "session_fusion.pt", "faiss.index"]:
            path = artifacts / name
            if path.exists():
                mlflow.log_artifact(str(path), artifact_path="production")
        mlflow.set_tag("stage", "production")
        run_id = mlflow.active_run().info.run_id

    client = mlflow.tracking.MlflowClient()
    try:
        client.create_registered_model(args.model_name)
    except Exception:
        pass
    client.create_model_version(
        name=args.model_name,
        source=f"runs:/{run_id}/production",
        run_id=run_id,
    )
    print(f"Registered {args.model_name} from run {run_id}")


if __name__ == "__main__":
    main()
