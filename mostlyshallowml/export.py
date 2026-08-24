"""Export a single model training run to a standalone, reproducible Python script.

Produces a self-contained script reproducing the exact preprocessing, model configuration,
splitting strategy, seed, and evaluation metrics without depending on MostlyShallowML internals.
"""

from pathlib import Path
import json
import textwrap
from mostlyshallowml.config import compute_settings_id, load_config, validate_config
from mostlyshallowml.models import get_model


def generate_export_script(
    config_path: str | Path,
    model_name: str,
    settings_id: str | None = None,
    output_script_path: str | Path | None = None,
) -> str:
    """Generate standalone Python code reproducing a single model run.

    Parameters
    ----------
    config_path : str or Path
        Path to the project config YAML file.
    model_name : str
        Name of the model to export (e.g. 'ridge', 'pls').
    settings_id : str, optional
        Specific settings_id to export if multiple combinations exist. If None,
        uses the first matching combination.
    output_script_path : str or Path, optional
        Destination filepath to write the standalone Python script.

    Returns
    -------
    str
        Source code of the generated Python script.
    """
    config_file = Path(config_path).resolve()
    project_dir = config_file.parent

    raw_config = load_config(config_file)
    config = validate_config(raw_config, project_dir)

    model_plugin = get_model(model_name, project_dir)

    # Expand all combinations declared in config for this model
    import itertools

    combinations = []
    for model_entry in config["models"]:
        if isinstance(model_entry, str) and model_entry == model_name:
            resolved = model_plugin.DEFAULT_SETTINGS.copy()
            sid = compute_settings_id(model_name, resolved)
            combinations.append((sid, resolved))
        elif isinstance(model_entry, dict) and model_name in model_entry:
            cfg_dict = model_entry[model_name] or {}
            keys = list(model_plugin.DEFAULT_SETTINGS.keys())
            value_lists = []
            for k in keys:
                val = cfg_dict.get(k, model_plugin.DEFAULT_SETTINGS[k])
                if isinstance(val, list):
                    value_lists.append(val)
                else:
                    value_lists.append([val])
            for combo in itertools.product(*value_lists):
                resolved = dict(zip(keys, combo))
                sid = compute_settings_id(model_name, resolved)
                combinations.append((sid, resolved))

    if not combinations:
        raise ValueError(f"Model '{model_name}' is not configured in {config_file.name}.")

    target_settings = None
    target_settings_id = None

    if settings_id is not None:
        # Match explicit settings_id
        for sid, resolved in combinations:
            if sid == settings_id:
                target_settings = resolved
                target_settings_id = sid
                break
        if target_settings is None:
            available_sids = [sid for sid, _ in combinations]
            raise ValueError(
                f"Settings ID '{settings_id}' not found for model '{model_name}'. "
                f"Available settings IDs: {available_sids}"
            )
    else:
        # If exactly one combination
        if len(combinations) == 1:
            target_settings_id, target_settings = combinations[0]
        else:
            # Multiple combinations in sweep: inspect runs.jsonl for best pooled score
            runs_file = project_dir / "runs.jsonl"
            best_sid = None
            best_mse = float("inf")

            if runs_file.exists():
                pooled_by_sid = {}
                with open(runs_file, "r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        for p in rec.get("pooled_metrics", []):
                            if p.get("model") == model_name:
                                sid = p.get("settings_id")
                                mse = p.get("pooled_scores", {}).get("mse")
                                if sid and mse is not None:
                                    pooled_by_sid.setdefault(sid, []).append(mse)

                for sid, _ in combinations:
                    if sid in pooled_by_sid and pooled_by_sid[sid]:
                        mean_pooled_mse = sum(pooled_by_sid[sid]) / len(pooled_by_sid[sid])
                        if mean_pooled_mse < best_mse:
                            best_mse = mean_pooled_mse
                            best_sid = sid

            if best_sid is not None:
                for sid, resolved in combinations:
                    if sid == best_sid:
                        target_settings_id = sid
                        target_settings = resolved
                        break
                print(
                    f"Selected best-scoring sweep combination for '{model_name}': "
                    f"settings_id='{target_settings_id}' (pooled MSE={best_mse:.6f}). "
                    f"Use --settings-id to export a different combination."
                )
            else:
                target_settings_id, target_settings = combinations[0]
                print(
                    f"Multiple sweep combinations found for '{model_name}' without recorded pooled results. "
                    f"Defaulting to first combination: settings_id='{target_settings_id}'. "
                    f"Use --settings-id to choose explicitly."
                )

    data_section = config["data"]
    split_section = config["split"]
    run_section = config.get("run", {})
    seed = run_section.get("seed", 42)

    data_file_rel = data_section["file"]
    data_full_path = (project_dir / data_file_rel).resolve() if not Path(data_file_rel).is_absolute() else Path(data_file_rel)

    # Expand glob patterns for inputs and output groups if present
    from mostlyshallowml.data import _read_dataframe, resolve_input_columns, resolve_output_groups
    if data_full_path.exists():
        df_cols = _read_dataframe(data_full_path).columns
        input_cols = resolve_input_columns(df_cols, data_section["inputs"], data_full_path.name)
        output_groups = resolve_output_groups(df_cols, data_section["outputs"], data_full_path.name)
        output_cols = [c for grp in output_groups for c in grp.columns]
    else:
        input_cols = data_section["inputs"]
        output_cols = data_section["outputs"]
    split_method = split_section.get("method", "random")
    group_col = split_section.get("group_column")
    folds = split_section.get("folds", 5)

    # Prepare model instantiation snippet
    if model_name == "ridge":
        model_import = "from sklearn.linear_model import Ridge"
        model_instantiation = f"Ridge(alpha={target_settings['alpha']})"
    elif model_name == "linear_regression":
        model_import = "from sklearn.linear_model import LinearRegression"
        model_instantiation = f"LinearRegression(fit_intercept={target_settings['fit_intercept']})"
    elif model_name == "lasso":
        model_import = "from sklearn.linear_model import Lasso"
        model_instantiation = f"Lasso(alpha={target_settings['alpha']}, max_iter={target_settings['max_iter']})"
    elif model_name == "pls":
        model_import = "from sklearn.cross_decomposition import PLSRegression"
        model_instantiation = f"PLSRegression(n_components={target_settings['components']}, max_iter={target_settings['max_iter']}, scale=True)"
    elif model_name == "svm":
        model_import = "from sklearn.svm import SVR"
        model_instantiation = f"SVR(kernel='{target_settings['kernel']}', C={target_settings['C']}, epsilon={target_settings['epsilon']})"
    elif model_name == "random_forest":
        model_import = "from sklearn.ensemble import RandomForestRegressor"
        model_instantiation = f"RandomForestRegressor(n_estimators={target_settings['trees']}, max_depth={target_settings['max_depth']}, random_state=42)"
    elif model_name == "gradient_boosting":
        model_import = "from sklearn.ensemble import GradientBoostingRegressor"
        model_instantiation = f"GradientBoostingRegressor(n_estimators={target_settings['trees']}, learning_rate={target_settings['learning_rate']}, max_depth={target_settings['max_depth']}, random_state=42)"
    else:
        model_import = "# Custom model estimator"
        model_instantiation = "None"

    use_scaler = "standard_scaler" in model_plugin.PREPROCESSING
    supports_multi = model_plugin.SUPPORTS_MULTIOUTPUT

    script_content = f'''"""Standalone training script exported from MostlyShallowML.

Model: {model_name} (Settings ID: {target_settings_id})
Settings: {json.dumps(target_settings)}
Dataset: {data_file_rel}
Split: {split_method} (folds={folds}, seed={seed})
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, root_mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold, GroupKFold
{model_import}

def main():
    # 1. Load Dataset
    data_path = "{data_file_rel}"
    df = pd.read_csv(data_path)
    
    input_cols = {repr(input_cols)}
    output_cols = {repr(output_cols)}
    
    X = df[input_cols]
    y = df[output_cols]
    
    # 2. Setup Splits
    split_method = "{split_method}"
    seed = {seed}
    folds = {folds}
    group_col = {repr(group_col)}
    
    if split_method == "random":
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(X))
    elif split_method == "grouped":
        splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(X, groups=df[group_col]))
    else:
        raise NotImplementedError(f"Split method {{split_method}} not supported in export.")
        
    print(f"Loaded dataset: {{len(df)}} rows, {{len(input_cols)}} inputs, {{len(output_cols)}} output(s).")
    print(f"Running {{folds}}-fold {{split_method}} cross-validation for {model_name}...")

    all_y_true = []
    all_y_pred = []
    
    # 3. Cross-Validation Loop
    for fold_idx, (train_idx, test_idx) in enumerate(splits, start=1):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        
        {"# Model fits joint multi-output" if supports_multi else "# Model fits separate per-column pipelines"}
        {"pipe_steps = [('standard_scaler', StandardScaler())]" if use_scaler else "pipe_steps = []"}
        
        if {supports_multi}:
            estimator = {model_instantiation}
            pipe = Pipeline(pipe_steps + [('estimator', estimator)])
            y_train_fit = y_train.iloc[:, 0].to_numpy() if len(output_cols) == 1 else y_train.to_numpy()
            pipe.fit(X_train, y_train_fit)
            y_pred = pipe.predict(X_test)
            if y_pred.ndim == 1:
                y_pred = y_pred.reshape(-1, 1)
        else:
            y_preds = []
            for col_idx, col in enumerate(output_cols):
                estimator = {model_instantiation}
                pipe = Pipeline(pipe_steps + [('estimator', estimator)])
                pipe.fit(X_train, y_train[col].to_numpy())
                y_preds.append(pipe.predict(X_test))
            y_pred = np.column_stack(y_preds)
            
        all_y_true.extend(y_test.to_numpy())
        all_y_pred.extend(y_pred)
        
        fold_mse = mean_squared_error(y_test.to_numpy(), y_pred)
        print(f"  Fold {{fold_idx}}/{{folds}} MSE: {{fold_mse:.6f}}")
        
    y_true_all = np.array(all_y_true)
    y_pred_all = np.array(all_y_pred)
    
    print("\\n=== POOLED EVALUATION RESULTS ===")
    for col_idx, col in enumerate(output_cols):
        yt = y_true_all[:, col_idx] if len(output_cols) > 1 else y_true_all.ravel()
        yp = y_pred_all[:, col_idx] if len(output_cols) > 1 else y_pred_all.ravel()
        mse = mean_squared_error(yt, yp)
        r2 = r2_score(yt, yp)
        print(f"Output '{{col}}': Pooled MSE = {{mse:.6f}} | Pooled R2 = {{r2:.6f}}")

if __name__ == "__main__":
    main()
'''

    if output_script_path:
        out_file = Path(output_script_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(script_content, encoding="utf-8")
        print(f"Exported training script to: {out_file}")

    return script_content
