"""Tests for saving trained models, separate vs joint mode artifacts, and lifecycle management."""

import csv
import io
import json
from pathlib import Path
import tempfile
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from mostlyshallowml.runner import run
from mostlyshallowml.project import delete_run


def test_default_save_models_is_disabled():
    """Verify that by default (save_models not set or false), no models are saved to disk."""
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

        # Verify results.jsonl records have saved_model_file: None
        results_file = tmp_path / "results.jsonl"
        with open(results_file, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

        assert len(records) == 2
        for rec in records:
            assert rec["saved_model_file"] is None

        # Verify models/ directory is not created
        assert not (tmp_path / "models").exists()


def test_joint_mode_saved_model_artifact_and_prediction_reproduction():
    """Verify that joint-mode models save a single Pipeline and reproduce predictions."""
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
  - ridge:
      alpha: 1.0
run:
  seed: 42
  save_models: true
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        src_data = Path("dev_data/synthetic_spectra_multioutput.csv")
        (tmp_path / "synthetic_spectra_multioutput.csv").write_text(src_data.read_text(encoding="utf-8"), encoding="utf-8")

        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(config_yaml, encoding="utf-8")

        run_id = run(cfg_file)

        results_file = tmp_path / "results.jsonl"
        with open(results_file, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

        # 2 outputs x 2 folds = 4 records, but only 2 unique model files (1 per fold)
        assert len(records) == 4
        pred_file = tmp_path / records[0]["predictions_file"]
        df_preds = pd.read_csv(pred_file)
        df_raw = pd.read_csv(tmp_path / "synthetic_spectra_multioutput.csv")

        seen_models = set()
        for rec in records:
            model_rel_path = rec["saved_model_file"]
            assert model_rel_path is not None
            assert model_rel_path.startswith("models/")
            assert model_rel_path.endswith(".joblib")

            model_abs_path = tmp_path / model_rel_path
            assert model_abs_path.exists()

            if model_rel_path not in seen_models:
                seen_models.add(model_rel_path)
                loaded_obj = joblib.load(model_abs_path)

                # Joint mode: loaded object MUST be a single sklearn Pipeline
                assert isinstance(loaded_obj, Pipeline)

                fold_preds = df_preds[df_preds["fold"] == rec["fold"]]
                test_sample_ids = fold_preds["sample_id"].to_numpy()
                X_test = df_raw.loc[test_sample_ids, ["wavelength_400", "wavelength_500"]]

                y_pred_loaded = loaded_obj.predict(X_test)
                assert y_pred_loaded.shape == (len(test_sample_ids), 2)
                assert np.allclose(y_pred_loaded[:, 0], fold_preds["predicted_concentration"].to_numpy(), rtol=1e-10)
                assert np.allclose(y_pred_loaded[:, 1], fold_preds["predicted_density"].to_numpy(), rtol=1e-10)


def test_separate_mode_saved_model_artifact_and_prediction_reproduction():
    """Verify that separate-mode models save a list[Pipeline] and reproduce predictions across all channels."""
    config_yaml = """
task: regression
data:
  file: synthetic_vector_spectral.csv
  inputs:
    - feat_1
    - feat_2
    - feat_3
    - feat_4
  outputs:
    - group: spectrum
      columns: "spec_*"
split:
  method: random
  folds: 2
models:
  - svm:
      C: 1.0
run:
  seed: 42
  save_models: true
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        src_data = Path("dev_data/synthetic_vector_spectral.csv")
        (tmp_path / "synthetic_vector_spectral.csv").write_text(src_data.read_text(encoding="utf-8"), encoding="utf-8")

        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(config_yaml, encoding="utf-8")

        run_id = run(cfg_file)

        results_file = tmp_path / "results.jsonl"
        with open(results_file, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

        assert len(records) == 2
        pred_file = tmp_path / records[0]["predictions_file"]
        df_preds = pd.read_csv(pred_file)
        df_raw = pd.read_csv(tmp_path / "synthetic_vector_spectral.csv")

        for rec in records:
            model_rel_path = rec["saved_model_file"]
            assert model_rel_path is not None
            model_abs_path = tmp_path / model_rel_path
            assert model_abs_path.exists()

            loaded_obj = joblib.load(model_abs_path)

            # Separate mode: loaded object MUST be a list of Pipelines (1 per output channel)
            assert isinstance(loaded_obj, list)
            assert len(loaded_obj) == 5
            for pipe in loaded_obj:
                assert isinstance(pipe, Pipeline)

            fold_preds = df_preds[df_preds["fold"] == rec["fold"]]
            test_sample_ids = fold_preds["sample_id"].to_numpy()
            X_test = df_raw.loc[test_sample_ids, ["feat_1", "feat_2", "feat_3", "feat_4"]]

            # Predict across list of pipelines
            y_pred_loaded = np.column_stack([pipe.predict(X_test) for pipe in loaded_obj])
            assert y_pred_loaded.shape == (len(test_sample_ids), 5)

            for c_idx, col_name in enumerate(["spec_1", "spec_2", "spec_3", "spec_4", "spec_5"]):
                pred_col = f"predicted_{col_name}"
                assert np.allclose(y_pred_loaded[:, c_idx], fold_preds[pred_col].to_numpy(), rtol=1e-10)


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
  save_models: true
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
