"""Main orchestration loop and CLI for MostlyShallowML."""

from datetime import datetime, timezone
import itertools
from pathlib import Path
import sys
import time
import uuid
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mostlyshallowml.config import compute_settings_id, load_config, validate_config
from mostlyshallowml.data import OutputGroup, load_dataset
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
    output_groups: list[OutputGroup] | None = None,
    output_cols: list[str] | None = None,
    sample_ids: np.ndarray | None = None,
    group_values: np.ndarray | None = None,
    fold_num: int | str = 1,
    run_id: str = "",
    predictions_file_path: str = "",
    task: str = "regression",
    models_dir: Path | None = None,
    models_rel_dir: str = "models",
) -> tuple[Pipeline | list[Pipeline], list[dict], list[dict]]:
    """Execute training and evaluation for a single cross-validation fold.

    Handles joint multi-output fitting for models supporting it natively,
    and separate per-column model fitting for fallback models.
    Scores and result records are computed per output group.
    """
    if output_groups is None:
        if output_cols is not None:
            output_groups = [OutputGroup(name=c, columns=[c]) for c in output_cols]
        else:
            output_groups = [OutputGroup(name=c, columns=[c]) for c in y.columns]

    all_output_cols = [c for grp in output_groups for c in grp.columns]

    if sample_ids is None:
        sample_ids = np.arange(len(X))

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
        if len(all_output_cols) == 1:
            y_train_fit = y_train[all_output_cols[0]].to_numpy()
        else:
            y_train_fit = y_train[all_output_cols].to_numpy()

        pipeline.fit(X_train, y_train_fit)
        elapsed_time = time.perf_counter() - start_time

        y_pred = pipeline.predict(X_test)
        if y_pred.ndim == 1:
            y_pred = y_pred.reshape(-1, 1)

        fitted_obj = pipeline

    else:
        # Fallback for models without native 2D target support (SVM, Gradient Boosting)
        output_mode = "separate"
        fitted_pipelines = []
        start_time = time.perf_counter()

        for col_name in all_output_cols:
            estimator_col = model_plugin.build_estimator(resolved_settings)
            pipe_col = build_pipeline(model_plugin.PREPROCESSING, estimator_col)
            y_train_col = y_train[col_name].to_numpy()
            pipe_col.fit(X_train, y_train_col)
            fitted_pipelines.append(pipe_col)

        elapsed_time = time.perf_counter() - start_time

        y_pred = np.column_stack([pipe.predict(X_test) for pipe in fitted_pipelines])
        fitted_obj = fitted_pipelines

    # Save model file if models_dir is provided
    saved_model_rel_path = None
    if models_dir is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        fold_slug = str(fold_num).replace(" ", "_")
        model_filename = f"{run_id}_{model_plugin.NAME}_{settings_id}_fold_{fold_slug}.joblib"
        model_abs_path = models_dir / model_filename
        joblib.dump(fitted_obj, model_abs_path)
        saved_model_rel_path = f"{models_rel_dir}/{model_filename}"

    # Generate result record per OutputGroup
    for grp in output_groups:
        grp_col_indices = [all_output_cols.index(col_name) for col_name in grp.columns]
        Y_true_grp = y_test[grp.columns].to_numpy()
        Y_pred_grp = y_pred[:, grp_col_indices]
        y_true_flat = Y_true_grp.ravel()
        y_pred_flat = Y_pred_grp.ravel()

        grp_scores = {}
        for metric_name, metric_plugin in metrics.items():
            if metric_name == "r2":
                grp_scores[metric_name] = float(metric_plugin.compute(Y_true_grp, Y_pred_grp))
            else:
                grp_scores[metric_name] = float(metric_plugin.compute(y_true_flat, y_pred_flat))

        record = {
            "run_id": run_id,
            "model": model_plugin.NAME,
            "settings": resolved_settings,
            "settings_id": settings_id,
            "fold": fold_num,
            "train_rows": len(train_idx),
            "test_rows": len(test_idx),
            "output": grp.name,
            "output_columns": len(grp.columns),
            "output_mode": output_mode,
            "scores": grp_scores,
            "time_taken": round(elapsed_time, 4),
            "status": "finished",
            "saved_model_file": saved_model_rel_path,
            "predictions_file": predictions_file_path,
        }
        result_records.append(record)

    # Generate wide prediction rows (1 row per test sample)
    for i in range(len(test_idx)):
        actuals = {c: float(y_test[c].iloc[i]) for c in all_output_cols}
        predictions = {c: float(y_pred[i, c_idx]) for c_idx, c in enumerate(all_output_cols)}
        row_dict = {
            "model": model_plugin.NAME,
            "settings_id": settings_id,
            "fold": fold_num,
            "sample_id": int(test_sample_ids[i]),
            "group_value": test_group_vals[i] if test_group_vals is not None else "",
            "actuals": actuals,
            "predictions": predictions,
        }
        prediction_rows.append(row_dict)

    return fitted_obj, result_records, prediction_rows


def format_bytes(num_bytes: float) -> str:
    """Format byte counts into human-readable strings."""
    if num_bytes < 1024:
        return f"{num_bytes:.0f} B"
    elif num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.1f} KB"
    elif num_bytes < 1024 ** 3:
        return f"{num_bytes / (1024 ** 2):.2f} MB"
    else:
        return f"{num_bytes / (1024 ** 3):.2f} GB"


def run(config_path: str | Path) -> str:
    """Execute a run described by a YAML configuration file.

    Parameters
    ----------
    config_path : str or Path
        Path to the configuration YAML file.

    Returns
    -------
    str
        The unique run_id.
    """
    cfg_path = Path(config_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    config = load_config(cfg_path)
    validate_config(config, config_dir=cfg_path.parent)

    run_id = f"run_{uuid.uuid4().hex[:8]}"
    started_iso = datetime.now(timezone.utc).isoformat()
    project_dir = cfg_path.parent.resolve()

    save_models = bool(config.get("run", {}).get("save_models", False))
    models_dir = (project_dir / "models") if save_models else None

    print(f"Loading configuration from: {cfg_path}")
    print(f"Project directory: {project_dir}")

    # Discover and register project-local plugins
    discover_models(project_dir)
    discover_metrics(project_dir)

    data_config = config["data"]
    split_config = config["split"]

    raw_file = data_config["file"]
    resolved_data_path = (project_dir / raw_file).resolve() if not Path(raw_file).is_absolute() else Path(raw_file)

    split_col = split_config.get("split_column")
    group_col = split_config.get("group_column")

    test_file = split_config.get("test_file")
    resolved_test_path = None
    if test_file:
        resolved_test_path = (project_dir / test_file).resolve() if not Path(test_file).is_absolute() else Path(test_file)

    dataset = load_dataset(
        file_path=resolved_data_path,
        input_cols=data_config["inputs"],
        output_specs=data_config["outputs"],
        group_col=group_col,
        split_col=split_col,
        test_file_path=resolved_test_path,
    )

    # Persist the exact resolved input columns in recorded config
    config["data"]["inputs"] = dataset.input_cols

    writer = ResultsWriter(project_dir=project_dir, run_id=run_id, output_cols=dataset.output_cols)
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

        # Build Cartesian product for parameters with lists
        param_names = list(base_settings.keys())
        param_val_lists = []
        for k in param_names:
            default_v = base_settings[k]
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

    # Calculate exact fit counts up front
    total_cols_count = len(dataset.output_cols)
    total_fits = 0
    family_total_fits = {}
    family_fits_per_fold = {}
    family_comb_counts = {}
    separate_models = set()

    for model_plugin, resolved_settings, settings_id in combinations:
        m_name = model_plugin.NAME
        if model_plugin.SUPPORTS_MULTIOUTPUT:
            fits_per_fold = 1
        else:
            fits_per_fold = total_cols_count
            if total_cols_count > 1:
                separate_models.add(m_name)

        comb_fits = fits_per_fold * len(splits)
        total_fits += comb_fits
        family_total_fits[m_name] = family_total_fits.get(m_name, 0) + comb_fits
        family_fits_per_fold[m_name] = fits_per_fold
        family_comb_counts[m_name] = family_comb_counts.get(m_name, 0) + 1

    records_expected = len(combinations) * len(splits) * len(dataset.output_groups)
    records_written = 0

    print("=" * 60)
    print(f"Starting run {run_id}:")
    print(f"  - Settings combinations: {len(combinations)}")
    print(f"  - Cross-validation folds: {len(splits)}")
    print(f"  - Output groups: {len(dataset.output_groups)} ({total_cols_count} total columns)")
    print(f"  - Total records to write: {records_expected}")
    print(f"  - Total model fits: {total_fits}")
    if separate_models:
        print(f"  - Separate-mode models ({', '.join(sorted(list(separate_models)))}): {total_cols_count} fits per fold.")
    if save_models:
        print(f"  - Model saving: enabled ({len(combinations) * len(splits)} total model files scheduled).")
    if total_fits >= 100:
        print(f"  [ALERT] High fit count: {total_fits} model fits scheduled. Execution may take significant time.")
    print("=" * 60)

    metrics = get_metrics_for_task(config.get("task", "regression"), project_dir)
    pooled_metrics = []

    family_completed_fits = {}
    family_first_fit_reported = set()
    family_first_storage_reported = set()
    family_rates = {}
    family_model_sizes = {}

    for model_plugin, resolved_settings, settings_id in combinations:
        m_name = model_plugin.NAME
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
                    output_groups=dataset.output_groups,
                    sample_ids=dataset.sample_ids,
                    group_values=dataset.group_values,
                    fold_num=fold_num,
                    run_id=run_id,
                    predictions_file_path=predictions_rel_path,
                    task=config.get("task", "regression"),
                    models_dir=models_dir,
                    models_rel_dir="models",
                )

                for rec in result_records:
                    writer.append_result(rec)
                    records_written += 1

                writer.append_predictions(pred_rows)
                if fold_num != "held-out test set":
                    comb_cv_predictions.extend(pred_rows)
                else:
                    comb_predefined_predictions.extend(pred_rows)

                fold_fits = family_fits_per_fold[m_name]
                family_completed_fits[m_name] = family_completed_fits.get(m_name, 0) + fold_fits
                elapsed_sec = result_records[0]["time_taken"] if result_records else 0.0

                if m_name not in family_first_fit_reported:
                    family_first_fit_reported.add(m_name)
                    time_per_fit = elapsed_sec / fold_fits if fold_fits > 0 else elapsed_sec
                    family_rates[m_name] = time_per_fit
                    rem_family_fits = family_total_fits[m_name] - family_completed_fits[m_name]
                    rem_family_sec = rem_family_fits * time_per_fit

                    # Calculate total remaining run estimate across all families
                    default_rate = float(np.mean(list(family_rates.values()))) if family_rates else time_per_fit
                    total_rem_sec = 0.0
                    for fam, fam_total in family_total_fits.items():
                        fam_done = family_completed_fits.get(fam, 0)
                        fam_rem = fam_total - fam_done
                        rate = family_rates.get(fam, default_rate)
                        total_rem_sec += fam_rem * rate

                    print(
                        f"  [Estimate] {m_name} first fold completed in {elapsed_sec:.3f}s "
                        f"({time_per_fit:.4f}s/fit). Remaining: ~{rem_family_sec:.1f}s for {m_name} | ~{total_rem_sec:.1f}s total run"
                    )

                # Report earned model storage estimate if model saving is enabled
                if save_models and m_name not in family_first_storage_reported and result_records and result_records[0].get("saved_model_file"):
                    family_first_storage_reported.add(m_name)
                    saved_rel_path = result_records[0]["saved_model_file"]
                    saved_abs_path = project_dir / saved_rel_path
                    if saved_abs_path.exists():
                        file_size = float(saved_abs_path.stat().st_size)
                        family_model_sizes[m_name] = file_size
                        fam_files = family_comb_counts[m_name] * len(splits)
                        fam_storage = file_size * fam_files

                        # Project total storage across all families
                        default_size = float(np.mean(list(family_model_sizes.values()))) if family_model_sizes else file_size
                        total_storage = 0.0
                        for fam, c_cnt in family_comb_counts.items():
                            f_size = family_model_sizes.get(fam, default_size)
                            total_storage += f_size * (c_cnt * len(splits))

                        print(
                            f"  [Storage] {m_name} first fold model saved ({format_bytes(file_size)}). "
                            f"Estimated {m_name} models total: ~{format_bytes(fam_storage)} | ~{format_bytes(total_storage)} total run"
                        )
                        if total_storage >= 1_000_000_000:
                            print(f"  [ALERT] High estimated model storage (~{format_bytes(total_storage)}). Ensure sufficient disk space.")

                print(f"  [Fold {fold_num}/{len(splits)}] {m_name} (settings: {settings_id}) finished.")

            except Exception as e:
                print(f"  [Fold {fold_num}/{len(splits)}] {model_plugin.NAME} (settings: {settings_id}) FAILED: {e}")
                for grp in dataset.output_groups:
                    failed_rec = {
                        "run_id": run_id,
                        "model": model_plugin.NAME,
                        "settings": resolved_settings,
                        "settings_id": settings_id,
                        "fold": fold_num,
                        "train_rows": len(train_idx),
                        "test_rows": len(test_idx),
                        "output": grp.name,
                        "output_columns": len(grp.columns),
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
            for grp in dataset.output_groups:
                Y_true_mat = np.array([[p["actuals"][c] for c in grp.columns] for p in comb_predefined_predictions])
                Y_pred_mat = np.array([[p["predictions"][c] for c in grp.columns] for p in comb_predefined_predictions])
                y_true_flat = Y_true_mat.ravel()
                y_pred_flat = Y_pred_mat.ravel()

                grp_pooled_scores = {}
                for m_name, m_plugin in metrics.items():
                    if m_name == "r2":
                        grp_pooled_scores[m_name] = float(m_plugin.compute(Y_true_mat, Y_pred_mat))
                    else:
                        grp_pooled_scores[m_name] = float(m_plugin.compute(y_true_flat, y_pred_flat))

                pooled_metrics.append({
                    "model": model_plugin.NAME,
                    "settings_id": settings_id,
                    "output": grp.name,
                    "output_columns": len(grp.columns),
                    "evaluation_type": "predefined_test_set",
                    "pooled_scores": grp_pooled_scores,
                })
        elif comb_cv_predictions:
            for grp in dataset.output_groups:
                Y_true_mat = np.array([[p["actuals"][c] for c in grp.columns] for p in comb_cv_predictions])
                Y_pred_mat = np.array([[p["predictions"][c] for c in grp.columns] for p in comb_cv_predictions])
                y_true_flat = Y_true_mat.ravel()
                y_pred_flat = Y_pred_mat.ravel()

                grp_pooled_scores = {}
                for m_name, m_plugin in metrics.items():
                    if m_name == "r2":
                        grp_pooled_scores[m_name] = float(m_plugin.compute(Y_true_mat, Y_pred_mat))
                    else:
                        grp_pooled_scores[m_name] = float(m_plugin.compute(y_true_flat, y_pred_flat))

                pooled_metrics.append({
                    "model": model_plugin.NAME,
                    "settings_id": settings_id,
                    "output": grp.name,
                    "output_columns": len(grp.columns),
                    "evaluation_type": "cross_validation_pooled",
                    "pooled_scores": grp_pooled_scores,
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
