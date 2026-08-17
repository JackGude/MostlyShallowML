"""Test configuration validation rules.

Verifies rejection of deprecated setting aliases, unknown models, unknown settings,
and unsupported tasks.
"""

from pathlib import Path
import pytest
from mostlyshallowml.config import validate_config


def test_validation_rejects_setting_aliases():
    """Verify that aliases like n_components and n_estimators are rejected with clear error messages."""
    project_dir = Path("dev_data")

    # 1. Reject n_components for pls
    config_pls = {
        "task": "regression",
        "data": {"file": "synthetic_spectra.csv", "inputs": ["w"], "outputs": ["y"]},
        "split": {"method": "random"},
        "models": [{"pls": {"n_components": 4}}],
    }
    with pytest.raises(ValueError, match="Use canonical name 'components'"):
        validate_config(config_pls, project_dir)

    # 2. Reject n_estimators for random_forest
    config_rf = {
        "task": "regression",
        "data": {"file": "synthetic_spectra.csv", "inputs": ["w"], "outputs": ["y"]},
        "split": {"method": "random"},
        "models": [{"random_forest": {"n_estimators": 50}}],
    }
    with pytest.raises(ValueError, match="Use canonical name 'trees'"):
        validate_config(config_rf, project_dir)

    # 3. Reject n_estimators for gradient_boosting
    config_gb = {
        "task": "regression",
        "data": {"file": "synthetic_spectra.csv", "inputs": ["w"], "outputs": ["y"]},
        "split": {"method": "random"},
        "models": [{"gradient_boosting": {"n_estimators": 50}}],
    }
    with pytest.raises(ValueError, match="Use canonical name 'trees'"):
        validate_config(config_gb, project_dir)
