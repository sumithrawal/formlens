"""MLflow conventions shared by every eval script (docs/mlflow.md).

- One experiment: "formlens-cascade".
- Each script run = one PARENT run (tag script=<name>), with NESTED child runs per stage
  (tag stage=<stage>), and per matrix row (tag matrix_row=<row name>, split=<split>).
- Every run carries the same params: model, all thresholds, normaliser version, calibration
  versions, git SHA, dataset checksum, split. So any number can be traced to exactly what made it.
- Calibrators live in the model registry with a "champion" alias (app/cascade/registry.py).

mlflow is imported lazily, so the API and the tests never need a tracking server.
"""
from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from .config import load_config
from .normalize import NORMALIZER_VERSION

EXPERIMENT = "formlens-cascade"
DEFAULT_URI = "sqlite:///mlflow.db"
# Same file as scripts/load_funsd.py checks on download.
FUNSD_SHA256 = "c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f"

# Standard metric names a matrix row may log (scripts/build_eval_matrix.py reads these).
MATRIX_METRICS = ("official_accuracy", "audited_accuracy", "pct_auto_accepted", "inr_per_doc",
                  "inr_per_correct_doc", "ece", "hit_at_3", "median_latency_s", "consistency")


def git_sha() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return os.getenv("GITHUB_SHA", "unknown")


def common_params(split: str, model: str | None = None, stage2_threshold: float | None = None,
                  calibration: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The params every run carries. All thresholds come from cascade.yaml (+ the template zones)."""
    from .template_memory import load_template_config
    cfg, tcfg = load_config(), load_template_config()
    p: dict[str, Any] = {
        "model": model or "none", "split": split, "git_sha": git_sha(), "dataset_sha256": FUNSD_SHA256,
        "normaliser_version": NORMALIZER_VERSION,
        "threshold_default": cfg.threshold, "stage2_threshold": stage2_threshold if stage2_threshold is not None else "-",
        "blur_threshold": cfg.blur_threshold, "accuracy_floor": cfg.accuracy_floor_f1,
        "template_reuse_image": tcfg.zones["image"].reuse, "template_partial_image": tcfg.zones["image"].partial,
        "template_reuse_text": tcfg.zones["text"].reuse, "template_partial_text": tcfg.zones["text"].partial,
        "jaccard_match": tcfg.jaccard_match,
    }
    p.update({f"threshold_{k}": v for k, v in sorted(cfg.field_type_thresholds.items())})
    cal = dict(calibration or {})
    p["calibration_version"] = ", ".join(f"{k}=v{v}" for k, v in sorted(cal.items())) or "none"
    return p


class Tracker:
    """Parent run + nested children. Disabled (all no-ops) with enabled=False, e.g. --no-mlflow."""

    def __init__(self, script: str, enabled: bool = True, experiment: str = EXPERIMENT) -> None:
        self.script, self.enabled = script, enabled
        self.mlflow = None
        if enabled:
            os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
            import mlflow
            mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_URI))
            mlflow.set_experiment(experiment)   # BatchWatch logs to its own experiment
            self.mlflow = mlflow

    @contextmanager
    def parent(self, run_name: str, params: Mapping[str, Any]) -> Iterator[Any]:
        if not self.enabled:
            yield None
            return
        with self.mlflow.start_run(run_name=run_name, tags={"script": self.script, "level": "parent"}) as run:
            self.mlflow.log_params(dict(params))
            yield run

    @contextmanager
    def child(self, stage: str, params: Mapping[str, Any], *, matrix_row: str | None = None,
              run_name: str | None = None) -> Iterator[Any]:
        if not self.enabled:
            yield None
            return
        tags = {"script": self.script, "level": "child", "stage": stage, "split": str(params.get("split", "-"))}
        if matrix_row:
            tags["matrix_row"] = matrix_row
        with self.mlflow.start_run(run_name=run_name or f"{stage}:{matrix_row or ''}", nested=True, tags=tags) as run:
            self.mlflow.log_params(dict(params))
            yield run

    def metrics(self, values: Mapping[str, Any]) -> None:
        """Log the numeric values; None and non-numbers are skipped (MLflow can't store them)."""
        if self.enabled:
            self.mlflow.log_metrics({k: float(v) for k, v in values.items()
                                     if isinstance(v, (int, float)) and not isinstance(v, bool)})

    def artifacts(self, *paths: Any) -> None:
        if self.enabled:
            for p in paths:
                if p and os.path.exists(str(p)):
                    self.mlflow.log_artifact(str(p))
