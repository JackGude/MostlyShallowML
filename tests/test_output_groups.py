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


def test_output_group_scoring_averages_across_columns():
    """Verify that multi-column output group scores are the arithmetic mean of column scores."""
    ridge_plugin = get_model("ridge")
    settings = {"alpha": 1.0}

    rng = np.random.RandomState(42)
    n_samples = 30
    X = pd.DataFrame(rng.randn(n_samples, 4), columns=[f"x_{i}" for i in range(4)])
    y = pd.DataFrame({
        "spec_1": rng.randn(n_samples),
        "spec_2": rng.randn(n_samples) * 2.0,
    })

    train_idx = np.arange(0, 20)
    test_idx = np.arange(20, 30)

    # 1 group of 2 columns
    group = OutputGroup(name="spectrum", columns=["spec_1", "spec_2"])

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
    assert rec["output_columns"] == 2

    # Verify score is mean of individual column MSEs
    y_pred = pipeline.predict(X.iloc[test_idx])
    mse_1 = np.mean((y["spec_1"].iloc[test_idx].to_numpy() - y_pred[:, 0]) ** 2)
    mse_2 = np.mean((y["spec_2"].iloc[test_idx].to_numpy() - y_pred[:, 1]) ** 2)
    expected_group_mse = (mse_1 + mse_2) / 2.0

    assert np.isclose(rec["scores"]["mse"], expected_group_mse)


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
