"""Linear regression model plugin."""

from sklearn.linear_model import LinearRegression
from mostlyshallowml.pipeline import STEP_STANDARD_SCALER

NAME = "linear_regression"
SUPPORTED_TASKS = ["regression"]
SUPPORTS_MULTIOUTPUT = True
PREPROCESSING = [STEP_STANDARD_SCALER]

DEFAULT_SETTINGS = {
    "fit_intercept": True,
}

SWEEP_RANGES = {}


def build_estimator(settings: dict | None = None) -> LinearRegression:
    """Instantiate a LinearRegression estimator with the provided settings."""
    cfg = DEFAULT_SETTINGS.copy()
    if settings:
        cfg.update(settings)
    return LinearRegression(fit_intercept=cfg["fit_intercept"])
