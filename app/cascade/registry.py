"""Calibrators in the MLflow model registry, loaded by the "champion" alias (docs/mlflow.md).

Registered models:
- formlens-ocr-calibration                       Stage 1 (Tesseract) calibration
- formlens-vision-calibration-<model id>         Stage 2 calibration, one per vision model
Each fit registers a new version and moves the "champion" alias to it. The evals load
`models:/<name>@champion`, so which version is in use is a registry setting, recorded in every
run's calibration_version param. Roll back = point the alias at an older version.

Only load models you registered yourself: MLflow's sklearn flavour unpickles the file.
"""
from __future__ import annotations

import os
import re

from .calibration import Calibrator

ALIAS = "champion"
OCR = "formlens-ocr-calibration"


def vision_name(model_id: str) -> str:
    """Registry names allow letters, digits, '-', '_' and '.': 'meta/muse-ember-1.1' -> '...-meta-muse-ember-1.1'."""
    return "formlens-vision-calibration-" + re.sub(r"[^A-Za-z0-9._-]+", "-", model_id)


def _mlflow():
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    import mlflow.sklearn  # noqa: F401  (registers the flavour on the mlflow module)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    return mlflow


def register(cal: Calibrator, name: str, description: str = "") -> int:
    """Log the calibrator in the ACTIVE run, register a new version, make it champion. Returns the version."""
    import numpy as np
    mlflow = _mlflow()
    info = mlflow.sklearn.log_model(cal.model, name="calibrator", registered_model_name=name,
                                    input_example=np.array([0.5, 0.9]))
    version = int(info.registered_model_version)
    client = mlflow.MlflowClient()
    if description:
        client.update_model_version(name, str(version), description=description)
    client.set_registered_model_alias(name, ALIAS, str(version))
    return version


def load_champion(name: str) -> tuple[Calibrator, int]:
    """(calibrator, version) for models:/<name>@champion. Raises if nothing is registered."""
    mlflow = _mlflow()
    try:
        version = int(mlflow.MlflowClient().get_model_version_by_alias(name, ALIAS).version)
    except Exception as e:      # MlflowException: no such model or alias
        raise LookupError(f"no '{ALIAS}' version of {name} in the registry: fit it first "
                          "(scripts.fit_ocr_calibration / scripts.run_cascade_eval)") from e
    return Calibrator(mlflow.sklearn.load_model(f"models:/{name}@{ALIAS}")), version
