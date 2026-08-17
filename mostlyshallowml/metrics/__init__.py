"""Dynamic metrics registry and discovery mechanism.

Discovers built-in metric plugins from the package directory and custom user plugins
from a 'metrics/' folder in the project directory, using the identical mechanism.
"""

import importlib.util
from pathlib import Path
from typing import Any

METRICS: dict[str, Any] = {}

REQUIRED_ATTRIBUTES = [
    "NAME",
    "SUPPORTED_TASKS",
    "HIGHER_IS_BETTER",
    "compute",
]


def _load_metric_plugin(file_path: Path, module_name: str | None = None):
    """Dynamically load and validate a metric plugin from a Python file.

    Raises
    ------
    AttributeError
        If any required attribute is missing from the plugin module.
    """
    if module_name is None:
        module_name = f"mostlyshallowml_metric_{file_path.stem}"

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        return None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for attr in REQUIRED_ATTRIBUTES:
        if not hasattr(module, attr):
            raise AttributeError(
                f"Metric plugin at '{file_path}' is missing required attribute '{attr}'."
            )

    return module


def discover_metrics(project_dir: str | Path | None = None) -> dict[str, Any]:
    """Discover and register all metric plugins in builtin and project directories.

    Parameters
    ----------
    project_dir : str or Path, optional
        Project directory containing an optional 'metrics/' subfolder.

    Returns
    -------
    dict
        Dictionary mapping metric names to metric plugin modules.
    """
    global METRICS
    METRICS.clear()

    # 1. Discover built-in metrics from package directory
    builtin_dir = Path(__file__).parent
    for py_file in sorted(builtin_dir.glob("*.py")):
        if py_file.name == "__init__.py" or py_file.name.startswith("_") or "__pycache__" in str(py_file):
            continue
        module = _load_metric_plugin(py_file)
        if module:
            METRICS[module.NAME] = module

    # 2. Discover user plugins from project_dir/metrics
    if project_dir is not None:
        user_metrics_dir = Path(project_dir) / "metrics"
        if user_metrics_dir.exists() and user_metrics_dir.is_dir():
            for py_file in sorted(user_metrics_dir.glob("*.py")):
                if py_file.name == "__init__.py" or py_file.name.startswith("_") or "__pycache__" in str(py_file):
                    continue
                module = _load_metric_plugin(py_file)
                if module:
                    if module.NAME in METRICS:
                        print(f"Note: User metric plugin at '{py_file}' overrides built-in metric '{module.NAME}'.")
                    METRICS[module.NAME] = module

    return METRICS


def get_metrics_for_task(task: str, project_dir: str | Path | None = None) -> dict[str, Any]:
    """Return dictionary of metric plugins applicable to the given task."""
    if not METRICS or project_dir is not None:
        discover_metrics(project_dir)

    return {name: m for name, m in METRICS.items() if task in m.SUPPORTED_TASKS}


# Auto-discover built-in metrics upon import
discover_metrics()
