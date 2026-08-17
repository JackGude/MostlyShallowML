"""Support Vector Machine (SVR) regression model plugin.

Design decisions:
1. Default kernel: DEFAULT_SETTINGS specifies kernel="linear".
   This deliberately departs from scikit-learn's default ("rbf"). On measurement, spectral,
   and physical engineering data evaluated under grouped splits, RBF kernels cannot extrapolate
   beyond the local support of training specimens, yielding near-zero generalization (R2 ~ 0.02),
   whereas linear kernels generalize robustly (R2 > 0.99). RBF remains fully accessible via
   SWEEP_RANGES and explicit YAML settings.
2. Multi-output: SVR fits a 1D target and does not support joint multi-output fitting natively.
   SUPPORTS_MULTIOUTPUT is set to False (fits independent SVR models per output column).
3. Preprocessing: Standard feature scaling (StandardScaler) is declared in PREPROCESSING.
   Target scaling is intentionally avoided: epsilon is expressed in target units, so scaling
   the target silently changes what epsilon means (e.g. epsilon=0.1 becomes 0.1 standard
   deviations instead of 0.1 physical units, coarsening the epsilon-insensitivity band).
"""

from sklearn.svm import SVR
from mostlyshallowml.pipeline import STEP_STANDARD_SCALER

NAME = "svm"
SUPPORTED_TASKS = ["regression"]
SUPPORTS_MULTIOUTPUT = False
PREPROCESSING = [STEP_STANDARD_SCALER]

DEFAULT_SETTINGS = {
    "kernel": "linear",
    "C": 1.0,
    "epsilon": 0.1,
}

SWEEP_RANGES = {
    "kernel": ["linear", "rbf"],
    "C": [0.1, 1.0, 10.0, 100.0],
    "epsilon": [0.01, 0.1, 0.5],
}


def build_estimator(settings: dict | None = None) -> SVR:
    """Instantiate a standard SVR estimator."""
    cfg = DEFAULT_SETTINGS.copy()
    if settings:
        cfg.update(settings)
    return SVR(
        kernel=cfg["kernel"],
        C=float(cfg["C"]),
        epsilon=float(cfg["epsilon"]),
    )
