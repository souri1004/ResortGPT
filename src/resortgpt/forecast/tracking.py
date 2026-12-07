"""Thin MLflow wrapper: one run per D1 pipeline execution, or a no-op when disabled.

The store is local (``mlruns/mlflow.db`` + ``mlruns/artifacts``); browse it with::

    .venv/Scripts/mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from resortgpt.common.io import ensure_dir
from resortgpt.common.logging import get_logger

log = get_logger(__name__)


class Tracker:
    def __init__(self, enabled: bool, tracking_dir: Path, experiment: str):
        self.enabled = enabled
        self.run_id: str | None = None
        if not enabled:
            return
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow

        self.mlflow = mlflow
        root = ensure_dir(tracking_dir)
        mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
        if mlflow.get_experiment_by_name(experiment) is None:
            mlflow.create_experiment(experiment,
                                     artifact_location=(root / "artifacts").resolve().as_uri())
        mlflow.set_experiment(experiment)

    @contextmanager
    def run(self, name: str, tags: dict[str, str] | None = None):
        if not self.enabled:
            yield self
            return
        with self.mlflow.start_run(run_name=name, tags=tags) as r:
            self.run_id = r.info.run_id
            yield self
        log.info("mlflow run %s logged", self.run_id)

    def params(self, params: dict[str, Any]) -> None:
        if self.enabled:
            self.mlflow.log_params({k: str(v)[:500] for k, v in params.items()})

    def metrics(self, metrics: dict[str, float], prefix: str = "") -> None:
        if self.enabled:
            clean = {f"{prefix}{k}": float(v) for k, v in metrics.items()
                     if v is not None and v == v}  # drop None / NaN
            self.mlflow.log_metrics(clean)

    def artifact(self, path: Path, folder: str | None = None) -> None:
        if self.enabled and Path(path).exists():
            self.mlflow.log_artifact(str(path), artifact_path=folder)
