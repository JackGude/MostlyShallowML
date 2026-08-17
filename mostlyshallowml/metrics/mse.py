"""Mean Squared Error (MSE) metric plugin."""

import numpy as np
from sklearn.metrics import mean_squared_error

NAME = "mse"
SUPPORTED_TASKS = ["regression"]
HIGHER_IS_BETTER = False


def compute(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Squared Error between true and predicted values."""
    return float(mean_squared_error(y_true, y_pred))
