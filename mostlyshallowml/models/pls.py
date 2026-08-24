"""Partial Least Squares (PLS) regression model plugin.

Design decision regarding preprocessing:
PLSRegression from scikit-learn standardizes predictors and targets internally
by default (scale=True). Declaring standard_scaler in PREPROCESSING would cause
redundant double-scaling. Preprocessing is therefore declared as empty ([]),
relying on PLSRegression's internal per-fold scaling.
"""

from sklearn.cross_decomposition import PLSRegression

NAME = "pls"
SUPPORTED_TASKS = ["regression"]
SUPPORTS_MULTIOUTPUT = True
PREPROCESSING = []  # Empty: PLSRegression standardizes internally by default

DEFAULT_SETTINGS = {
    "components": 2,
    "max_iter": 500,
}

SWEEP_RANGES = {
    "components": [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 35, 40],
}


def build_estimator(settings: dict | None = None) -> PLSRegression:
    """Instantiate a PLSRegression estimator with the provided settings."""
    cfg = DEFAULT_SETTINGS.copy()
    if settings:
        cfg.update(settings)
    return PLSRegression(
        n_components=int(cfg["components"]),
        max_iter=int(cfg["max_iter"]),
        scale=True,
    )
