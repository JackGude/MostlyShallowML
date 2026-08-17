"""Test dataset pre-validation, missing value checks, and glob column expansion.

Verifies:
1. Fast pre-validation rejects datasets containing NaNs before training begins.
2. Glob patterns (e.g. 'wavelength_*') expand correctly to exact column names.
3. Patterns matching zero columns raise an explicit error.
4. Unequal group sizes demonstrate divergence between Mean Fold MSE and Pooled MSE.
5. Mathematical identity: Pooled MSE equals sample-weighted mean of per-fold MSEs.
"""

import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from mostlyshallowml.data import load_dataset
from mostlyshallowml.runner import run


def test_missing_values_rejected_during_data_loading():
    """Verify that NaNs in selected columns are rejected upfront with column and row details."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        df = pd.read_csv("dev_data/synthetic_spectra.csv")
        df.loc[2, "wavelength_400"] = np.nan
        df.loc[5, "concentration"] = np.nan
        csv_path = tmp_path / "nan_data.csv"
        df.to_csv(csv_path, index=False)

        with pytest.raises(ValueError) as exc_info:
            load_dataset(
                file_path=csv_path,
                input_cols=["wavelength_400", "wavelength_450"],
                output_cols=["concentration"],
                group_col="specimen_id",
            )

        err_msg = str(exc_info.value)
        assert "contains missing values (NaN)" in err_msg
        assert "'wavelength_400': 1 missing row(s)" in err_msg
        assert "'concentration': 1 missing row(s)" in err_msg
        assert "impute or handle missing values" in err_msg


def test_glob_pattern_column_expansion():
    """Verify that glob patterns expand to matching columns and preserve order."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        df = pd.read_csv("dev_data/synthetic_spectra.csv")
        csv_path = tmp_path / "spectra.csv"
        df.to_csv(csv_path, index=False)

        ds = load_dataset(
            file_path=csv_path,
            input_cols=["wavelength_*"],
            output_cols=["concentration"],
        )

        expected_cols = [f"wavelength_{400 + i * 50}" for i in range(8)]
        assert ds.input_cols == expected_cols
        assert list(ds.X.columns) == expected_cols


def test_glob_pattern_zero_matches_raises_clear_error():
    """Verify that a glob pattern matching zero columns raises an actionable error."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        df = pd.read_csv("dev_data/synthetic_spectra.csv")
        csv_path = tmp_path / "spectra.csv"
        df.to_csv(csv_path, index=False)

        with pytest.raises(ValueError) as exc_info:
            load_dataset(
                file_path=csv_path,
                input_cols=["nonexistent_*"],
                output_cols=["concentration"],
            )

        assert "matched 0 columns" in str(exc_info.value)


def test_unequal_groups_pooled_vs_mean_divergence():
    """Verify that on unequal group sizes, sample-weighted pooled MSE diverges from unweighted mean fold MSE."""
    config_yaml = """
task: regression
data:
  file: synthetic_unequal_groups.csv
  inputs:
    - "wavelength_*"
  outputs:
    - concentration
split:
  method: grouped
  group_column: specimen_id
  folds: 5
models:
  - ridge:
      alpha: 1.0
run:
  seed: 42
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        data_src = Path("dev_data/synthetic_unequal_groups.csv")
        (tmp_path / "synthetic_unequal_groups.csv").write_text(data_src.read_text(encoding="utf-8"), encoding="utf-8")

        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(config_yaml, encoding="utf-8")

        run_id = run(cfg_file)

        # Read results
        fold_mses = []
        with open(tmp_path / "results.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                fold_mses.append(d["scores"]["mse"])

        mean_fold_mse = sum(fold_mses) / len(fold_mses)

        with open(tmp_path / "runs.jsonl", "r", encoding="utf-8") as f:
            run_rec = json.loads(f.readline())
            pooled_mse = run_rec["pooled_metrics"][0]["pooled_scores"]["mse"]

        # Assert they diverge measurably
        assert abs(mean_fold_mse - pooled_mse) > 0.005
        assert pooled_mse == pytest.approx(0.132265, rel=1e-3)


def test_pooled_mse_equals_sample_weighted_fold_mean_mathematical_identity():
    """Verify mathematical identity: Pooled MSE exactly equals test_rows-weighted mean of fold MSEs."""
    config_yaml = """
task: regression
data:
  file: synthetic_unequal_groups.csv
  inputs:
    - "wavelength_*"
  outputs:
    - concentration
split:
  method: grouped
  group_column: specimen_id
  folds: 5
models:
  - ridge:
      alpha: 1.0
run:
  seed: 42
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        data_src = Path("dev_data/synthetic_unequal_groups.csv")
        (tmp_path / "synthetic_unequal_groups.csv").write_text(data_src.read_text(encoding="utf-8"), encoding="utf-8")

        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(config_yaml, encoding="utf-8")

        run_id = run(cfg_file)

        # Collect per-fold test_rows and MSEs from results.jsonl
        fold_data = []
        with open(tmp_path / "results.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                fold_data.append((d["test_rows"], d["scores"]["mse"]))

        total_samples = sum(tr for tr, _ in fold_data)
        weighted_fold_mse = sum(tr * mse for tr, mse in fold_data) / total_samples

        # Read pooled MSE from runs.jsonl
        with open(tmp_path / "runs.jsonl", "r", encoding="utf-8") as f:
            run_rec = json.loads(f.readline())
            pooled_mse = run_rec["pooled_metrics"][0]["pooled_scores"]["mse"]

        # Assert bit-for-bit equality
        np.testing.assert_allclose(
            pooled_mse,
            weighted_fold_mse,
            rtol=1e-12,
            atol=1e-12,
            err_msg="Pooled MSE is not equal to sample-weighted mean of fold MSEs",
        )
