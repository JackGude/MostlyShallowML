"""Main orchestration loop and CLI for MostlyShallowML."""

from datetime import datetime, timezone
import itertools
from pathlib import Path
import sys
import time
import uuid
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mostlyshallowml.config import compute_settings_id, load_config, validate_config
from mostlyshallowml.data import load_dataset
from mostlyshallowml.metrics import discover_metrics, get_metrics_for_task
from mostlyshallowml.models import discover_models, get_model
from mostlyshallowml.pipeline import build_pipeline
from mostlyshallowml.results import ResultsWriter
from mostlyshallowml.splits import get_splits


def run_fold(
    model_plugin,
    resolved_settings: dict,
    settings_id: str,
    X: pd.DataFrame,
    y: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    output_cols: list[str],
    sample_ids: np.ndarray,
    group_values: np.ndarray | None,
    fold_num: int,
    run_id: str,
    predictions_file_path: str,
    task: str = "regression",
) -> tuple[Pipeline | list[Pipeline], list[dict], list[dict]]:
    """Execute training and evaluation for a single cross-validation fold.

    Handles joint multi-output fitting for models supporting it natively,
    and separate per-column model fitting for fallback models.
    """
    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    test_sample_ids = sample_ids[test_idx]
    test_group_vals = group_values[test_idx] if group_values is not None else None

    metrics = get_metrics_for_task(task)
    result_records = []
    prediction_rows = []

    if model_plugin.SUPPORTS_MULTIOUTPUT:
        output_mode = "joint"
        estimator = model_plugin.build_estimator(resolved_settings)
        pipeline = build_pipeline(model_plugin.PREPROCESSING, estimator)

        start_time = time.perf_counter()
        if len(output_cols) == 1:
            y_train_fit = y_train.iloc[:, 0].to_numpy()
        else:
            y_train_fit = y_train.to_numpy()

        pipeline.fit(X_train, y_train_fit)
        elapsed_time = time.perf_counter() - start_time

        y_pred = pipeline.predict(X_test)
        if y_pred.ndim == 1:
            y_pred = y_pred.reshape(-1, 1)

        for col_idx, col_name in enumerate(output_cols):
            y_true_col = y_test[col_name].to_numpy()
            y_pred_col = y_pred[:, col_idx]

            scores = {}
            for metric_name, metric_plugin in metrics.items():
                scores[metric_name] = metric_plugin.compute(y_true_col, y_pred_col)

            record = {
                "run_id": run_id,
                "model": model_plugin.NAME,
                "settings": resolved_settings,
                "settings_id": settings_id,
                "fold": fold_num,
                "train_rows": len(train_idx),
                "test_rows": len(test_idx),
                "output_column": col_name,
                "output_mode": output_mode,
                "scores": scores,
                "time_taken": round(elapsed_time, 4),
                "status": "finished",
                "saved_model_file": None,
                "predictions_file": predictions_file_path,
            }
            result_records.append(record)

            for i in range(len(test_idx)):
                row_dict = {
                    "model": model_plugin.NAME,
                    "settings_id": settings_id,
                    "fold": fold_num,
                    "output_column": col_name,
                    "sample_id": int(test_sample_ids[i]),
                    "group_value": test_group_vals[i] if test_group_vals is not None else "",
                    "actual": float(y_true_col[i]),
                    "predicted": float(y_pred_col[i]),
                }
                prediction_rows.append(row_dict)

        return pipeline, result_records, prediction_rows

    else:
        # Fallback for models without native 2D target support (SVM, Gradient Boosting)
        output_mode = "separate"
        fitted_pipelines = []
        start_time = time.perf_counter()

        for col_name in output_cols:
            estimator_col = model_plugin.build_estimator(resolved_settings)
            pipe_col = build_pipeline(model_plugin.PREPROCESSING, estimator_col)
            y_train_col = y_train[col_name].to_numpy()
            pipe_col.fit(X_train, y_train_col)
            fitted_pipelines.append(pipe_col)

        elapsed_time = time.perf_counter() - start_time

        for col_idx, col_name in enumerate(output_cols):
            pipe_col = fitted_pipelines[col_idx]
            y_true_col = y_test[col_name].to_numpy()
            y_pred_col = pipe_col.predict(X_test)

            scores = {}
            for metric_name, metric_plugin in metrics.items():
                scores[metric_name] = metric_plugin.compute(y_true_col, y_pred_col)

            record = {
                "run_id": run_id,
                "model": model_plugin.NAME,
                "settings": resolved_settings,
                "settings_id": settings_id,
                "fold": fold_num,
                "train_rows": len(train_idx),
                "test_rows": len(test_idx),
                "output_column": col_name,
                "output_mode": output_mode,
                "scores": scores,
                "time_taken": round(elapsed_time, 4),
                "status": "finished",
                "saved_model_file": None,
                "predictions_file": predictions_file_path,
            }
            result_records.append(record)

            for i in range(len(test_idx)):
                row_dict = {
                    "model": model_plugin.NAME,
                    "settings_id": settings_id,
                    "fold": fold_num,
                    "output_column": col_name,
                    "sample_id": int(test_sample_ids[i]),
                    "group_value": test_group_vals[i] if test_group_vals is not None else "",
                    "actual": float(y_true_col[i]),
                    "predicted": float(y_pred_col[i]),
                }
                prediction_rows.append(row_dict)

        return fitted_pipelines, result_records, prediction_rows


def run(config_path: str | Path) -> str:
    """Execute a run described by a YAML configuration file.

    Parameters
    ----------
    config_path : str or Path
        Path to the configuration YAML file.

    Returns
    -------
    str
        The run_id of the completed run.
    """
    config_file = Path(config_path).resolve()
    project_dir = config_file.parent

    print(f"Loading configuration from: {config_file}")
    print(f"Project directory: {project_dir}")

    # Discover built-in and project-level custom plugins
    discover_models(project_dir)
    discover_metrics(project_dir)

    raw_config = load_config(config_file)
    config = validate_config(raw_config, project_dir)

    started_iso = datetime.now(timezone.utc).isoformat()
    run_id = f"run_{uuid.uuid4().hex[:8]}"

    data_section = config["data"]
    resolved_data_path = (project_dir / data_section["file"]).resolve() if not Path(data_section["file"]).is_absolute() else Path(data_section["file"])

    split_config = config["split"]
    group_col = split_config.get("group_column")
    split_col = split_config.get("split_column") or split_config.get("train_test_column")
    test_file = split_config.get("test_file")
    resolved_test_path = None
    if test_file:
        resolved_test_path = (project_dir / test_file).resolve() if not Path(test_file).is_absolute() else Path(test_file)

    dataset = load_dataset(
        file_path=resolved_data_path,
        input_cols=data_section["inputs"],
        output_cols=data_section["outputs"],
        group_col=group_col,
        split_col=split_col,
        test_file_path=resolved_test_path,
    )

    # Persist the exact resolved input columns in recorded config
    config["data"]["inputs"] = dataset.input_cols

    writer = ResultsWriter(project_dir=project_dir, run_id=run_id)
    predictions_rel_path = str(Path("predictions") / f"predictions_{run_id}.csv")

    seed = config.get("run", {}).get("seed", 42)
    splits = list(get_splits(
        split_config=split_config,
        total_samples=dataset.total_rows,
        seed=seed,
        group_values=dataset.group_values,
        split_col_values=dataset.split_col_values,
        predefined_train_idx=dataset.predefined_train_idx,
        predefined_test_idx=dataset.predefined_test_idx,
    ))

    # Materialize models and settings combinations via Cartesian product for explicit sweeps
    combinations = []
    for model_entry in config["models"]:
        if isinstance(model_entry, str):
            model_name = model_entry
            model_settings = {}
        else:
            model_name, model_settings = next(iter(model_entry.items()))
            if model_settings is None:
                model_settings = {}

        model_plugin = get_model(model_name, project_dir)
        base_settings = model_plugin.DEFAULT_SETTINGS.copy()

        param_names = []
        param_val_lists = []
        for k, default_v in base_settings.items():
            param_names.append(k)
            if k in model_settings:
                val = model_settings[k]
                if isinstance(val, list):
                    param_val_lists.append(val)
                else:
                    param_val_lists.append([val])
            else:
                param_val_lists.append([default_v])

        # Expand Cartesian product of explicit settings lists
        for combination_vals in itertools.product(*param_val_lists):
            resolved_settings = dict(zip(param_names, combination_vals))
            settings_id = compute_settings_id(model_name, resolved_settings)
            combinations.append((model_plugin, resolved_settings, settings_id))

    records_expected = len(combinations) * len(splits) * len(dataset.output_cols)
    records_written = 0

    print(f"Starting run {run_id}: {len(combinations)} combination(s), {len(splits)} fold(s), {len(dataset.output_cols)} output(s) -> {records_expected} expected result record(s).")

    metrics = get_metrics_for_task(config.get("task", "regression"), project_dir)
    pooled_metrics = []

    for model_plugin, resolved_settings, settings_id in combinations:
        comb_cv_predictions = []
        comb_predefined_predictions = []

        for fold_num, train_idx, test_idx in splits:
            try:
                pipeline, result_records, pred_rows = run_fold(
                    model_plugin=model_plugin,
                    resolved_settings=resolved_settings,
                    settings_id=settings_id,
                    X=dataset.X,
                    y=dataset.y,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    output_cols=dataset.output_cols,
                    sample_ids=dataset.sample_ids,
                    group_values=dataset.group_values,
                    fold_num=fold_num,
                    run_id=run_id,
                    predictions_file_path=predictions_rel_path,
                    task=config.get("task", "regression"),
                )

                for rec in result_records:
                    writer.append_result(rec)
                    records_written += 1

                writer.append_predictions(pred_rows)
                if fold_num != "held-out test set":
                    comb_cv_predictions.extend(pred_rows)
                else:
                    comb_predefined_predictions.extend(pred_rows)

                print(f"  [Fold {fold_num}/{len(splits)}] {model_plugin.NAME} (settings: {settings_id}) finished.")

            except Exception as e:
                print(f"  [Fold {fold_num}/{len(splits)}] {model_plugin.NAME} (settings: {settings_id}) FAILED: {e}")
                for col_name in dataset.output_cols:
                    failed_rec = {
                        "run_id": run_id,
                        "model": model_plugin.NAME,
                        "settings": resolved_settings,
                        "settings_id": settings_id,
                        "fold": fold_num,
                        "train_rows": len(train_idx),
                        "test_rows": len(test_idx),
                        "output_column": col_name,
                        "output_mode": "joint" if model_plugin.SUPPORTS_MULTIOUTPUT else "separate",
                        "scores": {},
                        "time_taken": 0.0,
                        "status": f"failed: {e}",
                        "saved_model_file": None,
                        "predictions_file": predictions_rel_path,
                    }
                    writer.append_result(failed_rec)
                    records_written += 1

        is_predefined = (split_config.get("method") == "predefined")

        if is_predefined and comb_predefined_predictions:
            for col_name in dataset.output_cols:
                col_preds = [p for p in comb_predefined_predictions if p["output_column"] == col_name]
                if col_preds:
                    y_true_all = np.array([p["actual"] for p in col_preds])
                    y_pred_all = np.array([p["predicted"] for p in col_preds])
                    pooled_scores = {}
                    for m_name, m_plugin in metrics.items():
                        pooled_scores[m_name] = m_plugin.compute(y_true_all, y_pred_all)

                    pooled_metrics.append({
                        "model": model_plugin.NAME,
                        "settings_id": settings_id,
                        "output_column": col_name,
                        "evaluation_type": "predefined_test_set",
                        "pooled_scores": pooled_scores,
                    })
        elif comb_cv_predictions:
            for col_name in dataset.output_cols:
                col_preds = [p for p in comb_cv_predictions if p["output_column"] == col_name]
                if col_preds:
                    y_true_all = np.array([p["actual"] for p in col_preds])
                    y_pred_all = np.array([p["predicted"] for p in col_preds])
                    pooled_scores = {}
                    for m_name, m_plugin in metrics.items():
                        pooled_scores[m_name] = m_plugin.compute(y_true_all, y_pred_all)

                    pooled_metrics.append({
                        "model": model_plugin.NAME,
                        "settings_id": settings_id,
                        "output_column": col_name,
                        "evaluation_type": "cross_validation_pooled",
                        "pooled_scores": pooled_scores,
                    })

    finished_iso = datetime.now(timezone.utc).isoformat()

    dataset_info = {
        "filename": dataset.filename,
        "rows": dataset.total_rows,
        "cols": dataset.total_cols,
        "fingerprint": dataset.fingerprint,
    }
    if dataset.test_filename:
        dataset_info["test_filename"] = dataset.test_filename
        dataset_info["test_fingerprint"] = dataset.test_fingerprint

    # Write run completion record
    writer.write_run_record(
        started=started_iso,
        finished=finished_iso,
        config=config,
        dataset_info=dataset_info,
        split_info=split_config,
        seed=seed,
        records_expected=records_expected,
        records_written=records_written,
        pooled_metrics=pooled_metrics,
    )

    print(f"Run {run_id} completed: {records_written}/{records_expected} record(s) finished.")
    print(f"Results written to {writer.results_file} and {writer.runs_file}")
    print(f"Predictions written to {writer.predictions_file}")
    return run_id


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m mostlyshallowml.runner <config_path>")
        sys.exit(1)

    config_path = sys.argv[1]
    try:
        run(config_path)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
