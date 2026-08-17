"""R-squared (R2) coefficient of determination metric plugin."""

import numpy as np
from sklearn.metrics import r2_score

NAME = "r2"
SUPPORTED_TASKS = ["regression"]
HIGHER_IS_BETTER = True


def compute(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute R2 score between true and predicted values.

    Returns NaN if test set has fewer than 2 samples or zero variance.
    """
    if len(y_true) < 2 or np.var(y_true) == 0:
        return float("nan")
    return float(r2_score(y_true, y_pred))
