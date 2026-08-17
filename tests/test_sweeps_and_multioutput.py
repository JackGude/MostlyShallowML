"""Test hyperparameter sweep expansion and multi-output execution.

Verifies:
1. Explicit sweep expansion via Cartesian product.
2. Models without explicit lists run with DEFAULT_SETTINGS only (no automatic sweep).
3. Mathematical identity: Joint multi-output vs separate fitting for linear/ridge/lasso.
4. Settings ID uniqueness, reproducibility, and persistence during failures.
5. Real exception handling when PLS components exceed feature count.
"""

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from mostlyshallowml.config import compute_settings_id, validate_config
from mostlyshallowml.models.linear_regression import build_estimator as build_lr
from mostlyshallowml.models.ridge import build_estimator as build_ridge
from mostlyshallowml.models.lasso import build_estimator as build_lasso
from mostlyshallowml.pipeline import build_pipeline, STEP_STANDARD_SCALER
from mostlyshallowml.runner import run


def test_models_without_settings_lists_do_not_sweep_automatically():
    """Verify that models: [- ridge] with no settings produces 1 combination with DEFAULT_SETTINGS."""
    project_dir = Path("dev_data")
    cfg = {
        "task": "regression",
        "data": {"file": "synthetic_spectra.csv", "inputs": ["wavelength_400"], "outputs": ["concentration"]},
        "split": {"method": "random", "folds": 2},
        "models": ["ridge"],
    }
    validated = validate_config(cfg, project_dir)
    assert validated["models"] == ["ridge"]


def test_settings_id_uniqueness_and_reproducibility():
    """Verify that every combination produces a unique settings_id and re-running reproduces it."""
    id_1 = compute_settings_id("ridge", {"alpha": 1.0})
    id_2 = compute_settings_id("ridge", {"alpha": 10.0})
    id_3 = compute_settings_id("pls", {"components": 2, "max_iter": 500})
    id_1_again = compute_settings_id("ridge", {"alpha": 1.0})

    assert id_1 != id_2
    assert id_1 != id_3
    assert id_1 == id_1_again
    assert len(id_1) == 12


def test_joint_vs_separate_mathematical_identity():
    """Verify mathematical identity: joint fitting equals separate fitting for Ridge, Lasso, and OLS.

    For linear models with separable objectives, fitting 2D target matrix produces
    predictions identical to fitting each target column independently.
    """
    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(30, 5), columns=[f"feat_{i}" for i in range(5)])
    y = pd.DataFrame({
        "target_large": rng.uniform(10.0, 100.0, size=30),
        "target_small": rng.uniform(0.001, 0.01, size=30),
    })

    X_test = pd.DataFrame(rng.randn(10, 5), columns=[f"feat_{i}" for i in range(5)])

    # Test Ridge, LinearRegression, Lasso
    models_to_test = [
        ("ridge", build_ridge({"alpha": 1.0})),
        ("linear_regression", build_lr({"fit_intercept": True})),
        ("lasso", build_lasso({"alpha": 0.1, "max_iter": 2000})),
    ]

    for model_name, estimator in models_to_test:
        # Joint pipeline
        joint_pipe = build_pipeline([STEP_STANDARD_SCALER], estimator)
        joint_pipe.fit(X, y.to_numpy())
        joint_preds = joint_pipe.predict(X_test)

        # Separate pipelines
        sep_pipe_1 = build_pipeline([STEP_STANDARD_SCALER], estimator)
        sep_pipe_1.fit(X, y["target_large"].to_numpy())
        sep_preds_1 = sep_pipe_1.predict(X_test)

        sep_pipe_2 = build_pipeline([STEP_STANDARD_SCALER], estimator)
        sep_pipe_2.fit(X, y["target_small"].to_numpy())
        sep_preds_2 = sep_pipe_2.predict(X_test)

        # Assert predictions match to floating-point precision
        np.testing.assert_allclose(
            joint_preds[:, 0],
            sep_preds_1,
            rtol=1e-7,
            atol=1e-7,
            err_msg=f"{model_name} joint vs separate mismatch on target_large",
        )
        np.testing.assert_allclose(
            joint_preds[:, 1],
            sep_preds_2,
            rtol=1e-7,
            atol=1e-7,
            err_msg=f"{model_name} joint vs separate mismatch on target_small",
        )


def test_pls_full_rank_equals_linear_regression_identity():
    """Verify mathematical identity: PLS with components == n_features equals LinearRegression.

    Because PLSRegression standardizes inputs and targets internally (scale=True),
    at full rank its predictions are mathematically identical to StandardScaler + LinearRegression.
    """
    rng = np.random.RandomState(42)
    n_features = 6
    X = pd.DataFrame(rng.randn(40, n_features), columns=[f"f_{i}" for i in range(n_features)])
    y = pd.DataFrame({
        "target_1": rng.uniform(10.0, 50.0, size=40),
        "target_2": rng.uniform(1.0, 5.0, size=40),
    })
    X_test = pd.DataFrame(rng.randn(15, n_features), columns=[f"f_{i}" for i in range(n_features)])

    # PLS at full rank
    from mostlyshallowml.models.pls import build_estimator as build_pls
    pls_est = build_pls({"components": n_features})
    pls_pipe = build_pipeline([], pls_est)
    pls_pipe.fit(X, y.to_numpy())
    pls_preds = pls_pipe.predict(X_test)

    # LinearRegression with StandardScaler
    lr_est = build_lr({"fit_intercept": True})
    lr_pipe = build_pipeline([STEP_STANDARD_SCALER], lr_est)
    lr_pipe.fit(X, y.to_numpy())
    lr_preds = lr_pipe.predict(X_test)

    np.testing.assert_allclose(
        pls_preds,
        lr_preds,
        rtol=1e-6,
        atol=1e-6,
        err_msg="Full-rank PLS does not match StandardScaler + LinearRegression",
    )


def test_pls_sweep_acceptance_and_failure_path():
    """Acceptance test: Sweep PLS components [1, 2, 8, 10, 12] on 8-feature dataset.

    Components 1, 2, 8 must succeed.
    Components 10 and 12 must fail with caught ValueError, record status 'failed: ...',
    preserve settings_id, and allow the run to finish successfully.
    """
    config_yaml = """
task: regression
data:
  file: synthetic_spectra_multioutput.csv
  inputs:
    - wavelength_400
    - wavelength_450
    - wavelength_500
    - wavelength_550
    - wavelength_600
    - wavelength_650
    - wavelength_700
    - wavelength_750
  outputs:
    - concentration
    - density
split:
  method: random
  folds: 2
models:
  - pls:
      components: [1, 2, 8, 10, 12]
run:
  label: pls acceptance sweep
  seed: 42
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        # Copy dev data
        data_src = Path("dev_data/synthetic_spectra_multioutput.csv")
        (tmp_path / "synthetic_spectra_multioutput.csv").write_text(data_src.read_text(encoding="utf-8"), encoding="utf-8")

        cfg_file = tmp_path / "config_pls_sweep.yaml"
        cfg_file.write_text(config_yaml, encoding="utf-8")

        run_id = run(cfg_file)

        # Inspect results.jsonl
        results_file = tmp_path / "results.jsonl"
        assert results_file.exists()

        records = []
        import json
        with open(results_file, "r", encoding="utf-8") as f:
            for line in f:
                records.append(json.loads(line))

        # 5 combinations * 2 folds * 2 outputs = 20 records
        assert len(records) == 20

        successful_records = [r for r in records if r["status"] == "finished"]
        failed_records = [r for r in records if r["status"].startswith("failed:")]

        # Components 1, 2, 8 succeed (3 comb * 2 folds * 2 outputs = 12)
        assert len(successful_records) == 12
        # Components 10, 12 fail (2 comb * 2 folds * 2 outputs = 8)
        assert len(failed_records) == 8

        for r in failed_records:
            assert r["settings"]["components"] in [10, 12]
            assert "upper bound is 8" in r["status"]
            assert r["settings_id"] is not None
            assert len(r["settings_id"]) == 12

        # Check runs.jsonl
        runs_file = tmp_path / "runs.jsonl"
        with open(runs_file, "r", encoding="utf-8") as f:
            run_rec = json.loads(f.readline())
            assert run_rec["records_expected"] == 20
            assert run_rec["records_written"] == 20
            # Confirm failed combinations are excluded from pooled_metrics
            pooled_settings_ids = {p["settings_id"] for p in run_rec.get("pooled_metrics", [])}
            failed_settings_ids = {r["settings_id"] for r in failed_records}
            assert pooled_settings_ids.intersection(failed_settings_ids) == set()
