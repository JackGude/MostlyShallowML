"""Root Mean Squared Error (RMSE) metric plugin."""

import numpy as np
from sklearn.metrics import root_mean_squared_error

NAME = "rmse"
SUPPORTED_TASKS = ["regression"]
HIGHER_IS_BETTER = False


def compute(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error between true and predicted values."""
    return float(root_mean_squared_error(y_true, y_pred))
