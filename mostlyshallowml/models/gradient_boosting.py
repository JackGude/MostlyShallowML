"""Gradient Boosting regression model plugin.

GradientBoostingRegressor fits a 1D target and does not support joint multi-output fitting.
"""

from sklearn.ensemble import GradientBoostingRegressor

NAME = "gradient_boosting"
SUPPORTED_TASKS = ["regression"]
SUPPORTS_MULTIOUTPUT = False
PREPROCESSING = []  # Tree ensembles are invariant to monotonic feature scaling

DEFAULT_SETTINGS = {
    "trees": 100,
    "learning_rate": 0.1,
    "max_depth": 3,
}

SWEEP_RANGES = {
    "trees": [50, 100, 200],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "max_depth": [2, 3, 5],
}


def build_estimator(settings: dict | None = None) -> GradientBoostingRegressor:
    """Instantiate a GradientBoostingRegressor with the provided settings."""
    cfg = DEFAULT_SETTINGS.copy()
    if settings:
        cfg.update(settings)
    return GradientBoostingRegressor(
        n_estimators=int(cfg["trees"]),
        learning_rate=float(cfg["learning_rate"]),
        max_depth=int(cfg["max_depth"]) if cfg["max_depth"] is not None else None,
        random_state=42,
    )
