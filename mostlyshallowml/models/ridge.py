"""Ridge regression model plugin.

Model plugins answer one question: what estimator object should I use, configured this way?
Model plugins never touch data, never split, never fit, and never score.
"""

from sklearn.linear_model import Ridge
from mostlyshallowml.pipeline import STEP_STANDARD_SCALER

NAME = "ridge"
SUPPORTED_TASKS = ["regression"]
SUPPORTS_MULTIOUTPUT = True
PREPROCESSING = [STEP_STANDARD_SCALER]

DEFAULT_SETTINGS = {
    "alpha": 1.0,
}

SWEEP_RANGES = {
    "alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
}


def build_estimator(settings: dict | None = None) -> Ridge:
    """Instantiate a Ridge regressor with the provided settings.

    Parameters
    ----------
    settings : dict, optional
        Dictionary of hyperparameters (e.g. {'alpha': 1.0}).

    Returns
    -------
    Ridge
        Configured Ridge estimator instance.
    """
    cfg = DEFAULT_SETTINGS.copy()
    if settings:
        cfg.update(settings)
    return Ridge(alpha=float(cfg["alpha"]))
