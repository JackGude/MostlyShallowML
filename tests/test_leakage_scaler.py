"""Step 1 Behavioral Test: Verify zero data leakage in preprocessing across folds.

Asserts that feature scaling is calculated strictly inside the fold using only
that fold's training rows, and does NOT leak information from held-out test rows.
"""

import numpy as np
import pandas as pd
from mostlyshallowml.config import compute_settings_id
from mostlyshallowml.models import ridge
from mostlyshallowml.pipeline import STEP_STANDARD_SCALER
from mostlyshallowml.runner import run_fold


def test_scaler_mean_matches_training_fold_and_not_full_dataset():
    """Verify that StandardScaler fits only on the training slice of a fold.

    Constructs a dataset where training rows (0..18) have values around 0,
    while test row (19) contains an extreme outlier.
    """
    n_train = 19
    rng = np.random.RandomState(42)

    # 19 training samples around 0, 1 test sample with extreme outlier
    x_train_vals = rng.normal(loc=0.0, scale=1.0, size=(n_train, 2))
    x_test_vals = np.array([[1000.0, 1000.0]])

    x_vals = np.vstack([x_train_vals, x_test_vals])
    y_vals = np.vstack([rng.normal(loc=1.0, scale=0.5, size=(n_train, 1)), np.array([[50.0]])])

    X = pd.DataFrame(x_vals, columns=["feat_1", "feat_2"])
    y = pd.DataFrame(y_vals, columns=["target"])

    train_idx = np.arange(0, n_train)  # rows 0..18
    test_idx = np.array([n_train])     # row 19 (extreme outlier in test set)

    settings = {"alpha": 1.0}
    settings_id = compute_settings_id(ridge.NAME, settings)

    fitted_pipeline, result_records, pred_rows = run_fold(
        model_plugin=ridge,
        resolved_settings=settings,
        settings_id=settings_id,
        X=X,
        y=y,
        train_idx=train_idx,
        test_idx=test_idx,
        output_cols=["target"],
        sample_ids=np.arange(len(X)),
        group_values=None,
        fold_num=1,
        run_id="test_run",
        predictions_file_path="predictions_test_run.csv",
        task="regression",
    )

    scaler = fitted_pipeline.named_steps[STEP_STANDARD_SCALER]

    expected_train_mean = X.iloc[train_idx].mean(axis=0).to_numpy()
    full_dataset_mean = X.mean(axis=0).to_numpy()

    # 1. Scaler's learned mean MUST match the training rows' mean
    assert np.allclose(scaler.mean_, expected_train_mean), (
        f"Scaler mean {scaler.mean_} did not match training rows mean {expected_train_mean}"
    )

    # 2. Scaler's learned mean MUST NOT match the full dataset mean (which includes the test outlier)
    assert not np.allclose(scaler.mean_, full_dataset_mean), (
        f"Data leakage detected! Scaler mean {scaler.mean_} matches full dataset mean {full_dataset_mean}"
    )
