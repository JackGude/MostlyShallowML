"""Mean Absolute Error (MAE) metric plugin."""

import numpy as np
from sklearn.metrics import mean_absolute_error

NAME = "mae"
SUPPORTED_TASKS = ["regression"]
HIGHER_IS_BETTER = False


def compute(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Error between true and predicted values."""
    return float(mean_absolute_error(y_true, y_pred))
