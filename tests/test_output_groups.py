"""Tests for Output Groups configuration, scoring, and wide prediction formatting."""

import csv
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import pytest

from mostlyshallowml.config import validate_config
from mostlyshallowml.data import OutputGroup, resolve_output_groups, load_dataset
from mostlyshallowml.runner import run, run_fold
from mostlyshallowml.models.ridge import build_estimator as build_ridge
from mostlyshallowml.models import get_model


def test_resolve_output_groups_plain_strings():
    """Verify resolving plain string column names creates 1-column OutputGroups."""
    cols = ["wavelength_400", "concentration", "density"]
    groups = resolve_output_groups(cols, ["concentration", "density"], "test.csv")
    assert len(groups) == 2
    assert groups[0] == OutputGroup(name="concentration", columns=["concentration"])
    assert groups[1] == OutputGroup(name="density", columns=["density"])


def test_resolve_output_groups_dicts_and_globs():
    """Verify resolving group dictionaries with glob patterns."""
    cols = ["feat_1", "lcp_400", "lcp_410", "lcp_420", "rcp_400", "rcp_410", "rcp_420"]
    specs = [
        {"group": "LCP", "columns": "lcp_*"},
        {"group": "RCP", "columns": ["rcp_400", "rcp_*"]},
    ]
    groups = resolve_output_groups(cols, specs, "test.csv")
    assert len(groups) == 2
    assert groups[0].name == "LCP"
    assert groups[0].columns == ["lcp_400", "lcp_410", "lcp_420"]
    assert groups[1].name == "RCP"
    assert groups[1].columns == ["rcp_400", "rcp_410", "rcp_420"]


def test_resolve_output_groups_errors():
    """Verify validation errors for invalid output group specifications."""
    cols = ["col_a", "col_b", "col_c"]

    # Duplicate group name
    with pytest.raises(ValueError, match="Duplicate output group name"):
        resolve_output_groups(cols, ["col_a", "col_a"], "test.csv")

    # Duplicate group name in dicts
    with pytest.raises(ValueError, match="Duplicate output group name"):
        resolve_output_groups(cols, [{"group": "G1", "columns": "col_a"}, {"group": "G1", "columns": "col_b"}], "test.csv")

    # Column assigned to multiple groups
    with pytest.raises(ValueError, match="assigned to multiple output groups"):
        resolve_output_groups(cols, [{"group": "G1", "columns": "col_a"}, {"group": "G2", "columns": "col_a"}], "test.csv")

    # Non-matching pattern
    with pytest.raises(ValueError, match="Input pattern 'nonexistent_\\*' matched 0 columns"):
        resolve_output_groups(cols, [{"group": "G1", "columns": "nonexistent_*"}], "test.csv")


def test_output_group_scoring_flattened_cells_and_rmse_identity():
    """Verify that multi-column output group metrics are computed over flattened cells and RMSE == sqrt(MSE)."""
    ridge_plugin = get_model("ridge")
    settings = {"alpha": 1.0}

    rng = np.random.RandomState(42)
    n_samples = 30
    X = pd.DataFrame(rng.randn(n_samples, 4), columns=[f"x_{i}" for i in range(4)])
    y = pd.DataFrame({
        "spec_1": rng.randn(n_samples),
        "spec_2": rng.randn(n_samples) * 2.0,
        "spec_flat": np.full(n_samples, 10.0),  # Flat baseline region with 0 variance
    })

    train_idx = np.arange(0, 20)
    test_idx = np.arange(20, 30)

    # 1 group of 3 columns
    group = OutputGroup(name="spectrum", columns=["spec_1", "spec_2", "spec_flat"])

    pipeline, records, pred_rows = run_fold(
        model_plugin=ridge_plugin,
        resolved_settings=settings,
        settings_id="test_sid",
        X=X,
        y=y,
        train_idx=train_idx,
        test_idx=test_idx,
        output_groups=[group],
        fold_num=1,
        run_id="test_run",
        predictions_file_path="pred.csv",
    )

    assert len(records) == 1
    rec = records[0]
    assert rec["output"] == "spectrum"
    assert rec["output_columns"] == 3

    scores = rec["scores"]

    # 1. Critical mathematical invariant: RMSE MUST equal sqrt(MSE)
    assert np.isclose(scores["rmse"], np.sqrt(scores["mse"]), rtol=1e-12, atol=1e-12)

    # 2. Verify score matches flattened cell computation
    y_pred = pipeline.predict(X.iloc[test_idx])
    y_true_flat = y[["spec_1", "spec_2", "spec_flat"]].iloc[test_idx].to_numpy().ravel()
    y_pred_flat = y_pred.ravel()

    expected_mse = float(np.mean((y_true_flat - y_pred_flat) ** 2))
    expected_rmse = float(np.sqrt(expected_mse))
    expected_mae = float(np.mean(np.abs(y_true_flat - y_pred_flat)))

    assert np.isclose(scores["mse"], expected_mse, rtol=1e-12)
    assert np.isclose(scores["rmse"], expected_rmse, rtol=1e-12)
    assert np.isclose(scores["mae"], expected_mae, rtol=1e-12)
    from sklearn.metrics import r2_score
    Y_true_2d = y[["spec_1", "spec_2", "spec_flat"]].iloc[test_idx].to_numpy()
    expected_r2 = float(r2_score(Y_true_2d, y_pred, multioutput="variance_weighted"))
    assert np.isclose(scores["r2"], expected_r2, rtol=1e-12)


def test_wide_predictions_file_format():
    """Verify that predictions file is saved in wide format with actual_ and predicted_ columns."""
    config_yaml = """
task: regression
data:
  file: synthetic_spectra_multioutput.csv
  inputs:
    - wavelength_400
    - wavelength_500
  outputs:
    - concentration
    - density
split:
  method: random
  folds: 2
models:
  - ridge
run:
  seed: 42
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        data_src = Path("dev_data/synthetic_spectra_multioutput.csv")
        (tmp_path / "synthetic_spectra_multioutput.csv").write_text(data_src.read_text(encoding="utf-8"), encoding="utf-8")

        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(config_yaml, encoding="utf-8")

        run_id = run(cfg_file)

        pred_file = tmp_path / "predictions" / f"predictions_{run_id}.csv"
        assert pred_file.exists()

        with open(pred_file, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            expected_header = [
                "run_id",
                "model",
                "settings_id",
                "fold",
                "sample_id",
                "group_value",
                "actual_concentration",
                "predicted_concentration",
                "actual_density",
                "predicted_density",
            ]
            assert header == expected_header

            rows = list(reader)
            # In 2-fold CV on 50 samples with 1 model, there are 50 prediction rows (1 row per sample)
            assert len(rows) == 50
            for r in rows:
                assert r[0] == run_id
                assert r[1] == "ridge"
                assert len(r) == len(expected_header)
                # Verify numeric columns parse as floats
                float(r[6])
                float(r[7])
                float(r[8])
                float(r[9])


def test_output_group_r2_invariant_to_constant_column_offset():
    """Verify that multi-column group R2 is invariant to adding constant offsets to individual columns."""
    from sklearn.metrics import r2_score
    from mostlyshallowml.metrics import r2 as r2_plugin

    rng = np.random.RandomState(42)
    n_samples = 50
    Y_true = rng.randn(n_samples, 5) * 2.0
    Y_pred = Y_true + rng.normal(0, 0.2, size=(n_samples, 5))

    base_r2 = r2_plugin.compute(Y_true, Y_pred)

    # Shift column 2 by +1000.0 and column 4 by -500.0 on both true and predicted
    Y_true_shifted = Y_true.copy()
    Y_pred_shifted = Y_pred.copy()
    Y_true_shifted[:, 2] += 1000.0
    Y_pred_shifted[:, 2] += 1000.0
    Y_true_shifted[:, 4] -= 500.0
    Y_pred_shifted[:, 4] -= 500.0

    shifted_r2 = r2_plugin.compute(Y_true_shifted, Y_pred_shifted)

    # Variance-weighted R2 must be invariant to column offsets
    assert np.isclose(base_r2, shifted_r2, rtol=1e-12, atol=1e-12)

    # Grand-mean flattened R2 falsely inflates due to between-column offset variance
    flattened_orig_r2 = float(r2_score(Y_true.ravel(), Y_pred.ravel()))
    flattened_shifted_r2 = float(r2_score(Y_true_shifted.ravel(), Y_pred_shifted.ravel()))
    assert not np.isclose(flattened_orig_r2, flattened_shifted_r2, rtol=1e-3)
