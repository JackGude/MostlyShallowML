"""Test plugin discovery mechanism for models and metrics.

Verifies dynamic discovery from project directories and enforcement of plugin interfaces.
"""

import tempfile
from pathlib import Path
import numpy as np
import pytest
from mostlyshallowml.metrics import discover_metrics
from mostlyshallowml.models import discover_models


def test_metric_plugin_discovery_registers_custom_plugin_from_project_dir():
    """Verify that a custom metric in project_dir/metrics is discovered dynamically."""
    metric_code = """
NAME = "custom_max_error"
SUPPORTED_TASKS = ["regression"]
HIGHER_IS_BETTER = False

def compute(y_true, y_pred):
    return float(abs(y_true - y_pred).max())
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        metrics_dir = Path(tmp_dir) / "metrics"
        metrics_dir.mkdir()
        plugin_file = metrics_dir / "custom_max_error.py"
        plugin_file.write_text(metric_code, encoding="utf-8")

        metrics = discover_metrics(project_dir=tmp_dir)
        assert "custom_max_error" in metrics, "Failed to discover custom metric plugin from project directory."
        plugin = metrics["custom_max_error"]
        assert plugin.NAME == "custom_max_error"
        assert plugin.compute(np.array([1.0, 5.0]), np.array([1.0, 2.0])) == 3.0

    # Reset metrics registry back to builtins
    discover_metrics()


def test_model_plugin_discovery_registers_custom_plugin_from_project_dir():
    """Verify that a custom model in project_dir/models is discovered dynamically."""
    model_code = """
from sklearn.dummy import DummyRegressor

NAME = "custom_dummy"
SUPPORTED_TASKS = ["regression"]
SUPPORTS_MULTIOUTPUT = True
PREPROCESSING = []
DEFAULT_SETTINGS = {"strategy": "mean"}
SWEEP_RANGES = {"strategy": ["mean", "median"]}

def build_estimator(settings=None):
    cfg = DEFAULT_SETTINGS.copy()
    if settings:
        cfg.update(settings)
    return DummyRegressor(strategy=cfg["strategy"])
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        models_dir = Path(tmp_dir) / "models"
        models_dir.mkdir()
        plugin_file = models_dir / "custom_dummy.py"
        plugin_file.write_text(model_code, encoding="utf-8")

        models = discover_models(project_dir=tmp_dir)
        assert "custom_dummy" in models, "Failed to discover custom model plugin from project directory."
        plugin = models["custom_dummy"]
        assert plugin.NAME == "custom_dummy"
        estimator = plugin.build_estimator({"strategy": "median"})
        assert estimator.strategy == "median"

    # Reset models registry back to builtins
    discover_models()


def test_plugin_missing_attribute_raises_clear_error():
    """Verify that a plugin missing mandatory interface attributes raises an AttributeError."""
    broken_code = """
NAME = "broken_model"
# Missing other required attributes
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        models_dir = Path(tmp_dir) / "models"
        models_dir.mkdir()
        plugin_file = models_dir / "broken.py"
        plugin_file.write_text(broken_code, encoding="utf-8")

        with pytest.raises(AttributeError, match="missing required attribute"):
            discover_models(project_dir=tmp_dir)

    # Reset models registry back to builtins
    discover_models()
