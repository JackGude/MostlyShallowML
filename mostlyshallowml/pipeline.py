"""Pipeline assembly for cross-validation folds.

All preprocessing (such as feature scaling) is assembled into an sklearn Pipeline
and fitted strictly within each cross-validation fold using ONLY that fold's training data.
This guarantees zero data leakage across folds.
"""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

STEP_STANDARD_SCALER = "standard_scaler"
STEP_ESTIMATOR = "estimator"

# Map declared preprocessing names to transformer instances or factories
TRANSFORMER_REGISTRY = {
    STEP_STANDARD_SCALER: StandardScaler,
}


def build_pipeline(preprocessing_steps: list[str], estimator) -> Pipeline:
    """Build an sklearn Pipeline with the declared preprocessing transformers followed by the estimator.

    Parameters
    ----------
    preprocessing_steps : list[str]
        Ordered list of preprocessing step names (e.g. ['standard_scaler']).
    estimator : Any
        An unfitted scikit-learn compatible estimator.

    Returns
    -------
    Pipeline
        An unfitted sklearn Pipeline instance.
    """
    steps = []
    for step_name in preprocessing_steps:
        if step_name not in TRANSFORMER_REGISTRY:
            raise ValueError(f"Unknown preprocessing step: '{step_name}'. Known steps: {list(TRANSFORMER_REGISTRY.keys())}")
        transformer_cls = TRANSFORMER_REGISTRY[step_name]
        steps.append((step_name, transformer_cls()))

    steps.append((STEP_ESTIMATOR, estimator))
    return Pipeline(steps)
