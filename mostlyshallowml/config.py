"""Configuration loading and validation for MostlyShallowML."""

import hashlib
import json
from pathlib import Path
import yaml
from mostlyshallowml.models import MODELS


def compute_settings_id(model_name: str, resolved_settings: dict) -> str:
    """Compute a canonical, deterministic short hash for a model and its resolved settings.

    Keys are sorted and serialization is standardized so identical combinations
    produce identical IDs regardless of key ordering.
    """
    payload = json.dumps({"model": model_name, "settings": resolved_settings}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def load_config(config_path: str | Path) -> dict:
    """Load and parse a YAML configuration file.

    Parameters
    ----------
    config_path : str or Path
        Path to the YAML settings file.

    Returns
    -------
    dict
        Parsed configuration dictionary.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        try:
            config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML syntax in configuration file '{path}': {e}") from e

    if not isinstance(config, dict):
        raise ValueError(f"Configuration file '{path}' must contain a YAML mapping (dictionary).")

    return config


def validate_config(config: dict, config_dir: str | Path) -> dict:
    """Validate configuration schema, values, and consistency before any execution.

    Parameters
    ----------
    config : dict
        Parsed configuration dictionary.
    config_dir : str or Path
        Directory containing the configuration file, used to resolve relative paths.

    Returns
    -------
    dict
        Validated configuration dictionary.

    Raises
    ------
    ValueError
        If any required field is missing, malformed, or invalid.
    """
    config_dir = Path(config_dir)

    # 1. Task validation
    task = config.get("task")
    if not task:
        raise ValueError("Missing required configuration field: 'task'.")
    if task != "regression":
        raise ValueError(f"Unsupported task: '{task}'. Version 0.5 only supports 'regression'.")

    # 2. Data section validation
    data_section = config.get("data")
    if not isinstance(data_section, dict):
        raise ValueError("Missing or invalid 'data' section in configuration.")

    data_file = data_section.get("file")
    if not data_file:
        raise ValueError("Missing required 'data.file' path in configuration.")

    resolved_data_path = (config_dir / data_file).resolve() if not Path(data_file).is_absolute() else Path(data_file)
    if not resolved_data_path.exists():
        raise ValueError(f"Dataset file does not exist: {resolved_data_path} (resolved from '{data_file}')")

    inputs = data_section.get("inputs")
    if not inputs or not isinstance(inputs, list):
        raise ValueError("'data.inputs' must be a non-empty list of input column names.")

    outputs = data_section.get("outputs")
    if not outputs or not isinstance(outputs, list):
        raise ValueError("'data.outputs' must be a non-empty list of output column names or group specifications.")

    # Validate output entries (strings or {'group': name, 'columns': [...]})
    output_col_specs = []
    seen_group_names = set()
    for idx, out_entry in enumerate(outputs):
        if isinstance(out_entry, str):
            if not out_entry.strip():
                raise ValueError(f"'data.outputs' entry at index {idx} cannot be an empty string.")
            group_name = out_entry
            if group_name in seen_group_names:
                raise ValueError(f"Duplicate output group name '{group_name}' at index {idx}.")
            seen_group_names.add(group_name)
            output_col_specs.append(out_entry)
        elif isinstance(out_entry, dict):
            if "group" not in out_entry or "columns" not in out_entry:
                raise ValueError(f"Output group specification at index {idx} must contain 'group' and 'columns' keys, got: {out_entry}")
            group_name = out_entry["group"]
            if not isinstance(group_name, str) or not group_name.strip():
                raise ValueError(f"Output group name at index {idx} must be a non-empty string, got: {group_name}")
            if group_name in seen_group_names:
                raise ValueError(f"Duplicate output group name '{group_name}' at index {idx}.")
            seen_group_names.add(group_name)
            col_spec = out_entry["columns"]
            if isinstance(col_spec, str):
                if not col_spec.strip():
                    raise ValueError(f"Output group '{group_name}' 'columns' cannot be an empty string.")
                output_col_specs.append(col_spec)
            elif isinstance(col_spec, list):
                if not col_spec:
                    raise ValueError(f"Output group '{group_name}' 'columns' must be a non-empty list of strings.")
                for c_idx, c in enumerate(col_spec):
                    if not isinstance(c, str) or not c.strip():
                        raise ValueError(f"Output group '{group_name}' column at index {c_idx} must be a non-empty string.")
                    output_col_specs.append(c)
            else:
                raise ValueError(f"Output group '{group_name}' 'columns' must be a string or list of strings, got {type(col_spec).__name__}.")
        else:
            raise ValueError(f"Invalid 'data.outputs' specification at index {idx}: {out_entry}. Must be a string or dictionary.")

    # Check for disjoint inputs and outputs (exact non-glob overlap)
    exact_inputs = [i for i in inputs if isinstance(i, str) and not any(c in i for c in ["*", "?", "["])]
    exact_outputs = [o for o in output_col_specs if isinstance(o, str) and not any(c in o for c in ["*", "?", "["])]
    overlap = set(exact_inputs).intersection(set(exact_outputs))
    if overlap:
        raise ValueError(f"Columns cannot be both input and output: {sorted(list(overlap))}")

    # Check that group_column was not misplaced under data section
    if "group_column" in data_section:
        raise ValueError("Misplaced 'group_column' in 'data' section. 'group_column' must be defined under 'split:'.")

    # 3. Split section validation (Rule 5: Split method is always explicit, no silent defaults)
    split_section = config.get("split")
    if not isinstance(split_section, dict):
        raise ValueError("Missing required 'split' section in configuration.")

    split_method = split_section.get("method")
    if not split_method:
        raise ValueError("Missing required 'split.method'. Splitting method must be explicitly specified (e.g. 'random', 'grouped', 'predefined').")

    allowed_methods = ["random", "grouped", "predefined"]
    if split_method not in allowed_methods:
        raise ValueError(f"Unsupported split method: '{split_method}'. Allowed methods: {allowed_methods}")

    # Grouped split validation
    if split_method == "grouped":
        group_col = split_section.get("group_column")
        if not group_col or not isinstance(group_col, str):
            raise ValueError("Grouped splitting requires 'split.group_column' specifying the column name.")

    # Held out groups validation (applicable to random or grouped)
    held_out_groups = split_section.get("held_out_groups")
    if held_out_groups is not None:
        if not isinstance(held_out_groups, list) or len(held_out_groups) == 0:
            raise ValueError("'split.held_out_groups' must be a non-empty list of group identifiers.")
        group_col = split_section.get("group_column")
        if not group_col or not isinstance(group_col, str):
            raise ValueError("Using 'split.held_out_groups' requires 'split.group_column' to be specified.")

    # Predefined split validation
    if split_method == "predefined":
        split_col = split_section.get("split_column") or split_section.get("train_test_column")
        test_file = split_section.get("test_file")

        if not split_col and not test_file:
            raise ValueError("Predefined splitting requires either 'split.split_column' or 'split.test_file'.")
        if split_col and test_file:
            raise ValueError("Predefined splitting cannot specify both 'split.split_column' and 'split.test_file'.")

        if test_file:
            resolved_test_path = (config_dir / test_file).resolve() if not Path(test_file).is_absolute() else Path(test_file)
            if not resolved_test_path.exists():
                raise ValueError(f"Predefined test file does not exist: {resolved_test_path} (resolved from '{test_file}')")
    else:
        folds = split_section.get("folds", 5)
        if not isinstance(folds, int) or folds < 2:
            raise ValueError(f"'split.folds' must be an integer >= 2, got {folds}.")

    # 4. Models section validation
    models_section = config.get("models")
    if not models_section or not isinstance(models_section, list):
        raise ValueError("'models' must be a non-empty list of model specifications.")

    for idx, model_entry in enumerate(models_section):
        if isinstance(model_entry, str):
            model_name = model_entry
            model_settings = {}
        elif isinstance(model_entry, dict) and len(model_entry) == 1:
            model_name, model_settings = next(iter(model_entry.items()))
            if model_settings is None:
                model_settings = {}
            if not isinstance(model_settings, dict):
                raise ValueError(f"Settings for model '{model_name}' at index {idx} must be a dictionary, got {type(model_settings).__name__}.")
        else:
            raise ValueError(f"Invalid model specification format at index {idx}: {model_entry}")

        if model_name not in MODELS:
            raise ValueError(f"Unrecognized model '{model_name}' at index {idx}. Available models: {sorted(list(MODELS.keys()))}")

        model_plugin = MODELS[model_name]

        # Validate task support
        if task not in model_plugin.SUPPORTED_TASKS:
            raise ValueError(
                f"Model '{model_name}' does not support task '{task}'. Supported tasks: {model_plugin.SUPPORTED_TASKS}"
            )

        # Validate settings keys (strict canonical names only, no aliases)
        valid_keys = set(model_plugin.DEFAULT_SETTINGS.keys())
        unknown_keys = set(model_settings.keys()) - valid_keys
        if unknown_keys:
            # Provide helpful specific guidance if a known alias was attempted
            if "n_components" in unknown_keys and "components" in valid_keys:
                raise ValueError(f"Unrecognized setting 'n_components' for model '{model_name}'. Use canonical name 'components'.")
            if "n_estimators" in unknown_keys and "trees" in valid_keys:
                raise ValueError(f"Unrecognized setting 'n_estimators' for model '{model_name}'. Use canonical name 'trees'.")

            raise ValueError(
                f"Unrecognized setting(s) {sorted(list(unknown_keys))} for model '{model_name}'. "
                f"Valid settings: {sorted(list(valid_keys))}"
            )

    # 5. Run section validation
    run_section = config.get("run", {})
    if not isinstance(run_section, dict):
        raise ValueError("'run' section must be a dictionary.")

    seed = run_section.get("seed", 42)
    if not isinstance(seed, int):
        raise ValueError(f"'run.seed' must be an integer, got {seed} ({type(seed).__name__}).")

    label = run_section.get("label")
    if label is not None and not isinstance(label, str):
        raise ValueError(f"'run.label' must be a string if provided, got {label}.")

    save_models = run_section.get("save_models", False)
    if not isinstance(save_models, bool):
        raise ValueError(f"'run.save_models' must be a boolean (true/false), got {save_models} ({type(save_models).__name__}).")

    return config
