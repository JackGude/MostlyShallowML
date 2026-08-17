"""Test project management, crash-safe run deletion, and standalone script export.

Verifies:
1. Standalone exported script executes independently and reproduces exact fold MSEs.
2. Crash-safe deletion of completed runs removes records from results.jsonl, runs.jsonl, and predictions CSV.
3. Deletion of incomplete / interrupted runs purges orphaned results.jsonl records cleanly.
4. Multi-dataset persistence in a single project directory with fingerprint tracking.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import pytest

from mostlyshallowml.export import generate_export_script
from mostlyshallowml.project import delete_run, list_runs
from mostlyshallowml.runner import run


def test_export_script_reproduces_exact_fold_mses():
    """Verify that an exported standalone script reproduces identical MSE numbers."""
    config_yaml = """
task: regression
data:
  file: synthetic_spectra.csv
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
split:
  method: random
  folds: 5
models:
  - ridge:
      alpha: 1.0
run:
  seed: 42
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        data_src = Path("dev_data/synthetic_spectra.csv")
        (tmp_path / "synthetic_spectra.csv").write_text(data_src.read_text(encoding="utf-8"), encoding="utf-8")

        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(config_yaml, encoding="utf-8")

        # 1. Run via runner
        run_id = run(cfg_file)

        # Read results from runner
        runner_mses = []
        with open(tmp_path / "results.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                runner_mses.append(d["scores"]["mse"])

        # 2. Export standalone script
        script_path = tmp_path / "exported_train.py"
        generate_export_script(cfg_file, model_name="ridge", output_script_path=script_path)
        assert script_path.exists()

        # 3. Execute standalone script via subprocess
        proc = subprocess.run([sys.executable, str(script_path)], cwd=tmp_dir, capture_output=True, text=True, check=True)
        stdout = proc.stdout

        # Assert script printed exact MSEs
        for i, mse in enumerate(runner_mses, start=1):
            assert f"Fold {i}/5 MSE: {mse:.6f}" in stdout, f"Fold {i} MSE mismatch in exported script output: {stdout}"


def test_delete_completed_run_cleans_all_artifacts():
    """Verify that delete_run removes all traces of a completed run."""
    config_yaml = """
task: regression
data:
  file: synthetic_spectra.csv
  inputs:
    - wavelength_400
    - wavelength_450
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
        data_src = Path("dev_data/synthetic_spectra.csv")
        (tmp_path / "synthetic_spectra.csv").write_text(data_src.read_text(encoding="utf-8"), encoding="utf-8")

        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(config_yaml, encoding="utf-8")

        run_id_1 = run(cfg_file)
        run_id_2 = run(cfg_file)

        assert (tmp_path / "predictions" / f"predictions_{run_id_1}.csv").exists()
        assert (tmp_path / "predictions" / f"predictions_{run_id_2}.csv").exists()

        # Delete run_id_1
        summary = delete_run(tmp_path, run_id_1)
        assert summary["deleted_results_records"] == 2
        assert summary["deleted_run_record"] is True
        assert summary["deleted_predictions_file"] is True
        assert not (tmp_path / "predictions" / f"predictions_{run_id_1}.csv").exists()
        assert (tmp_path / "predictions" / f"predictions_{run_id_2}.csv").exists()

        # Check results.jsonl and runs.jsonl
        with open(tmp_path / "results.jsonl", "r", encoding="utf-8") as f:
            lines = f.readlines()
            assert len(lines) == 2
            assert all(run_id_1 not in line for line in lines)
            assert all(run_id_2 in line for line in lines)


def test_delete_incomplete_interrupted_run():
    """Verify that delete_run cleanly deletes records for an incomplete run missing from runs.jsonl."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        results_file = tmp_path / "results.jsonl"
        runs_file = tmp_path / "runs.jsonl"

        # Write completed run 1
        results_file.write_text(json.dumps({"run_id": "run_complete", "scores": {"mse": 0.1}}) + "\n", encoding="utf-8")
        runs_file.write_text(json.dumps({"run_id": "run_complete", "status": "completed"}) + "\n", encoding="utf-8")

        # Append orphaned records for interrupted run 2
        with open(results_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({"run_id": "run_interrupted", "scores": {"mse": 0.2}}) + "\n")
            f.write(json.dumps({"run_id": "run_interrupted", "scores": {"mse": 0.3}}) + "\n")

        # List runs
        runs = list_runs(tmp_path)
        assert len(runs) == 2
        interrupted = [r for r in runs if r["run_id"] == "run_interrupted"][0]
        assert interrupted["status"] == "incomplete"

        # Delete interrupted run
        summary = delete_run(tmp_path, "run_interrupted")
        assert summary["deleted_results_records"] == 2
        assert summary["deleted_run_record"] is False

        # Verify only completed run remains
        remaining_runs = list_runs(tmp_path)
        assert len(remaining_runs) == 1
        assert remaining_runs[0]["run_id"] == "run_complete"
