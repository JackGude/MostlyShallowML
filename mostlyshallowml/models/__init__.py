"""Dynamic model registry and discovery mechanism.

Discovers built-in model plugins from the package directory and custom user plugins
from a 'models/' folder in the project directory, using the identical mechanism.
"""

import importlib.util
from pathlib import Path
from typing import Any

MODELS: dict[str, Any] = {}

REQUIRED_ATTRIBUTES = [
    "NAME",
    "SUPPORTED_TASKS",
    "SUPPORTS_MULTIOUTPUT",
    "PREPROCESSING",
    "DEFAULT_SETTINGS",
    "SWEEP_RANGES",
    "build_estimator",
]


def _load_model_plugin(file_path: Path, module_name: str | None = None):
    """Dynamically load and validate a model plugin from a Python file.

    Raises
    ------
    AttributeError
        If any required attribute is missing from the plugin module.
    """
    if module_name is None:
        module_name = f"mostlyshallowml_model_{file_path.stem}"

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        return None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for attr in REQUIRED_ATTRIBUTES:
        if not hasattr(module, attr):
            raise AttributeError(
                f"Model plugin at '{file_path}' is missing required attribute '{attr}'."
            )

    return module


def discover_models(project_dir: str | Path | None = None) -> dict[str, Any]:
    """Discover and register all model plugins from builtin and project directories.

    Parameters
    ----------
    project_dir : str or Path, optional
        Project directory containing an optional 'models/' subfolder.

    Returns
    -------
    dict
        Dictionary mapping model names to model plugin modules.
    """
    global MODELS
    MODELS.clear()

    # 1. Discover built-in models from package directory
    builtin_dir = Path(__file__).parent
    for py_file in sorted(builtin_dir.glob("*.py")):
        if py_file.name == "__init__.py" or py_file.name.startswith("_") or "__pycache__" in str(py_file):
            continue
        module = _load_model_plugin(py_file)
        if module:
            MODELS[module.NAME] = module

    # 2. Discover user plugins from project_dir/models
    if project_dir is not None:
        user_models_dir = Path(project_dir) / "models"
        if user_models_dir.exists() and user_models_dir.is_dir():
            for py_file in sorted(user_models_dir.glob("*.py")):
                if py_file.name == "__init__.py" or py_file.name.startswith("_") or "__pycache__" in str(py_file):
                    continue
                module = _load_model_plugin(py_file)
                if module:
                    if module.NAME in MODELS:
                        print(f"Note: User model plugin at '{py_file}' overrides built-in model '{module.NAME}'.")
                    MODELS[module.NAME] = module

    return MODELS


def get_model(name: str, project_dir: str | Path | None = None):
    """Retrieve model plugin by name."""
    if not MODELS or project_dir is not None:
        discover_models(project_dir)

    if name not in MODELS:
        raise ValueError(
            f"Unrecognized model '{name}'. Available models: {sorted(list(MODELS.keys()))}"
        )
    return MODELS[name]


# Auto-discover built-in models upon import
discover_models()
