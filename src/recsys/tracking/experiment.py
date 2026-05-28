from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class ExperimentTracker:
    """Unified experiment tracking for MLflow and optional Weights & Biases."""

    def __init__(
        self,
        backend: str = "mlflow",
        mlflow_uri: str = "file:./mlruns",
        experiment_name: str = "two-stage-recsys",
        wandb_project: str | None = None,
    ):
        self.backend = backend
        self.mlflow_uri = mlflow_uri
        self.experiment_name = experiment_name
        self.wandb_project = wandb_project
        self._wandb = None

        if backend in ("mlflow", "both"):
            import mlflow

            mlflow.set_tracking_uri(mlflow_uri)
            mlflow.set_experiment(experiment_name)

        if backend in ("wandb", "both"):
            try:
                import wandb

                self._wandb = wandb
            except ImportError:
                logger.warning("wandb not installed; pip install -e '.[wandb]' to enable")

    def start_run(self, run_name: str) -> Any:
        if self.backend in ("mlflow", "both"):
            import mlflow

            return mlflow.start_run(run_name=run_name)
        if self._wandb and self.wandb_project:
            return self._wandb.init(project=self.wandb_project, name=run_name)
        return None

    def log_params(self, params: dict[str, Any]) -> None:
        if self.backend in ("mlflow", "both"):
            import mlflow

            mlflow.log_params(params)
        if self._wandb:
            self._wandb.config.update(params)

    def log_metric(self, name: str, value: float, step: int | None = None) -> None:
        if self.backend in ("mlflow", "both"):
            import mlflow

            mlflow.log_metric(name, value, step=step)
        if self._wandb:
            self._wandb.log({name: value}, step=step)
