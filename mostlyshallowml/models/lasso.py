"""Lasso regression model plugin."""

from sklearn.linear_model import Lasso
from mostlyshallowml.pipeline import STEP_STANDARD_SCALER

NAME = "lasso"
SUPPORTED_TASKS = ["regression"]
SUPPORTS_MULTIOUTPUT = True
PREPROCESSING = [STEP_STANDARD_SCALER]

DEFAULT_SETTINGS = {
    "alpha": 1.0,
    "max_iter": 1000,
}

SWEEP_RANGES = {
    "alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
}


def build_estimator(settings: dict | None = None) -> Lasso:
    """Instantiate a Lasso regressor with the provided settings."""
    cfg = DEFAULT_SETTINGS.copy()
    if settings:
        cfg.update(settings)
    return Lasso(alpha=float(cfg["alpha"]), max_iter=int(cfg["max_iter"]))
