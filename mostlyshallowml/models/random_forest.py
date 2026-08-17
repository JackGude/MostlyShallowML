"""Random Forest regression model plugin.

Multi-output design decision:
While scikit-learn's RandomForestRegressor accepts 2D target arrays, its splitting
criterion averages unweighted squared error across outputs. If targets have different
scales (e.g. concentration ~ 10-90 vs density ~ 1-5), the higher-variance target
completely dominates split decisions, causing the smaller-variance target to degrade.
Therefore, SUPPORTS_MULTIOUTPUT is set to False to fit independent tree ensembles per
output column, ensuring unbiased, scale-invariant predictions across all outputs.
"""

from sklearn.ensemble import RandomForestRegressor

NAME = "random_forest"
SUPPORTED_TASKS = ["regression"]
SUPPORTS_MULTIOUTPUT = False  # Fits separate models per output to avoid unweighted scale-dominance
PREPROCESSING = []  # Tree ensembles are invariant to monotonic feature scaling

DEFAULT_SETTINGS = {
    "trees": 100,
    "max_depth": None,
}

SWEEP_RANGES = {
    "trees": [50, 100, 200, 500],
    "max_depth": [None, 5, 10, 20],
}


def build_estimator(settings: dict | None = None) -> RandomForestRegressor:
    """Instantiate a RandomForestRegressor with the provided settings."""
    cfg = DEFAULT_SETTINGS.copy()
    if settings:
        cfg.update(settings)
    return RandomForestRegressor(
        n_estimators=int(cfg["trees"]),
        max_depth=cfg["max_depth"],
        random_state=42,
    )
