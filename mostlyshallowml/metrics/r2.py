"""R-squared (R2) coefficient of determination metric plugin."""

import numpy as np
from sklearn.metrics import r2_score

NAME = "r2"
SUPPORTED_TASKS = ["regression"]
HIGHER_IS_BETTER = True


def compute(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute R2 score between true and predicted values.

    For 2D multi-column arrays, computes variance-weighted R2:
        R2 = 1 - sum(SSE_j) / sum(SStot_j)
    where each column is centered around its own mean, avoiding between-column
    offset inflation and suppressing flat near-zero-variance channels.

    For 1D arrays, computes standard single-target R2.
    Returns NaN if test set has fewer than 2 samples or total variance is zero.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim == 2 and y_true.shape[1] > 1:
        if len(y_true) < 2:
            return float("nan")
        total_var = np.sum(np.var(y_true, axis=0))
        if total_var == 0 or np.isnan(total_var):
            return float("nan")
        return float(r2_score(y_true, y_pred, multioutput="variance_weighted"))
    else:
        y_true_flat = y_true.ravel()
        y_pred_flat = y_pred.ravel()
        if len(y_true_flat) < 2 or np.var(y_true_flat) == 0:
            return float("nan")
        return float(r2_score(y_true_flat, y_pred_flat))
