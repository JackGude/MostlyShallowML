"""Tests for saving trained models and model artifacts lifecycle."""

import csv
import json
from pathlib import Path
import tempfile
import joblib
import numpy as np
import pandas as pd
import pytest

from mostlyshallowml.runner import run
from mostlyshallowml.project import delete_run


def test_saved_models_created_and_reproduce_predictions():
    """Verify that models are saved to models/ directory and reproduce predictions exactly."""
    config_yaml = """
task: regression
data:
  file: synthetic_spectra.csv
  inputs:
    - wavelength_400
    - wavelength_500
  outputs:
    - concentration
split:
  method: random
  folds: 2
models:
  - ridge:
      alpha: 1.0
run:
  seed: 42
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        src_data = Path("dev_data/synthetic_spectra.csv")
        (tmp_path / "synthetic_spectra.csv").write_text(src_data.read_text(encoding="utf-8"), encoding="utf-8")

        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(config_yaml, encoding="utf-8")

        run_id = run(cfg_file)

        # Verify results.jsonl records
        results_file = tmp_path / "results.jsonl"
        assert results_file.exists()
        with open(results_file, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

        assert len(records) == 2
        for rec in records:
            model_rel_path = rec["saved_model_file"]
            assert model_rel_path is not None
            assert model_rel_path.startswith("models/")
            assert model_rel_path.endswith(".joblib")

            model_abs_path = tmp_path / model_rel_path
            assert model_abs_path.exists()

            # Load model and verify prediction
            loaded_model = joblib.load(model_abs_path)
            assert hasattr(loaded_model, "predict")

            # Load predictions file to verify match
            pred_file = tmp_path / rec["predictions_file"]
            df_preds = pd.read_csv(pred_file)
            fold_preds = df_preds[df_preds["fold"] == rec["fold"]]

            # Feed test inputs through loaded pipeline
            df_raw = pd.read_csv(tmp_path / "synthetic_spectra.csv")
            test_sample_ids = fold_preds["sample_id"].to_numpy()
            X_test = df_raw.loc[test_sample_ids, ["wavelength_400", "wavelength_500"]]
            y_pred_loaded = loaded_model.predict(X_test)

            assert np.allclose(y_pred_loaded, fold_preds["predicted_concentration"].to_numpy(), rtol=1e-10)


def test_delete_run_removes_saved_model_files():
    """Verify that delete_run removes all saved model files for the run."""
    config_yaml = """
task: regression
data:
  file: synthetic_spectra.csv
  inputs:
    - wavelength_400
    - wavelength_500
  outputs:
    - concentration
split:
  method: random
  folds: 3
models:
  - ridge
run:
  seed: 42
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        src_data = Path("dev_data/synthetic_spectra.csv")
        (tmp_path / "synthetic_spectra.csv").write_text(src_data.read_text(encoding="utf-8"), encoding="utf-8")

        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(config_yaml, encoding="utf-8")

        run_id = run(cfg_file)

        models_dir = tmp_path / "models"
        saved_files = list(models_dir.glob(f"{run_id}_*.joblib"))
        assert len(saved_files) == 3

        # Delete the run
        res = delete_run(tmp_path, run_id)
        assert res["deleted_model_files"] == 3
        assert len(list(models_dir.glob(f"{run_id}_*.joblib"))) == 0
