"""Tests for cost reporting before a run and earned wall-clock time estimation."""

import io
from pathlib import Path
import sys
import tempfile
import pytest

from mostlyshallowml.runner import run


def test_cost_reporting_fit_counts_and_estimates(capsys):
    """Verify exact fit counts, separate-mode multiplier, and earned time estimates."""
    config_yaml = """
task: regression
data:
  file: synthetic_vector_spectral.csv
  inputs:
    - feat_1
    - feat_2
  outputs:
    - group: spectrum
      columns: "spec_*"
split:
  method: grouped
  group_column: specimen_id
  folds: 2
models:
  - ridge
  - svm:
      kernel: linear
run:
  seed: 42
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        src_data = Path("dev_data/synthetic_vector_spectral.csv")
        (tmp_path / "synthetic_vector_spectral.csv").write_text(src_data.read_text(encoding="utf-8"), encoding="utf-8")

        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(config_yaml, encoding="utf-8")

        run_id = run(cfg_file)
        captured = capsys.readouterr().out

        # Ridge: joint (1 fit/fold * 2 folds = 2 fits)
        # SVM: separate (5 cols * 1 fit/col/fold * 2 folds = 10 fits)
        # Total fits: 12
        assert "Settings combinations: 2" in captured
        assert "Cross-validation folds: 2" in captured
        assert "Output groups: 1 (5 total columns)" in captured
        assert "Total model fits: 12" in captured
        assert "Separate-mode models (svm): 5 fits per fold." in captured

        # Earned wall-clock estimates
        assert "[Estimate] ridge first fold completed in" in captured
        assert "[Estimate] svm first fold completed in" in captured


def test_cost_reporting_high_fit_count_warning(capsys):
    """Verify warning alert when fit count exceeds threshold (>= 100 fits)."""
    # 5 folds, 5 spectral columns -> separate models do 25 fits per combination
    # 4 combinations of SVM + 1 combination of Ridge -> 4 * 25 + 5 = 105 fits
    config_yaml = """
task: regression
data:
  file: synthetic_vector_spectral.csv
  inputs:
    - feat_1
    - feat_2
  outputs:
    - group: spectrum
      columns: "spec_*"
split:
  method: grouped
  group_column: specimen_id
  folds: 5
models:
  - ridge
  - svm:
      kernel: [linear, rbf]
      C: [0.1, 1.0]
run:
  seed: 42
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        src_data = Path("dev_data/synthetic_vector_spectral.csv")
        (tmp_path / "synthetic_vector_spectral.csv").write_text(src_data.read_text(encoding="utf-8"), encoding="utf-8")

        cfg_file = tmp_path / "config_high_fits.yaml"
        cfg_file.write_text(config_yaml, encoding="utf-8")

        run_id = run(cfg_file)
        captured = capsys.readouterr().out

        # 5 folds * (1 ridge + 4 svm * 5 cols) = 5 * 21 = 105 fits
        assert "Total model fits: 105" in captured
        assert "[ALERT] High fit count: 105 model fits scheduled." in captured
