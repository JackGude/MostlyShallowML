"""Project management utilities for MostlyShallowML.

Supports listing runs, inspecting project history, and crash-safe pruning / deletion of runs.
"""

import json
import os
from pathlib import Path
import tempfile
from typing import Any


def list_runs(project_dir: str | Path) -> list[dict[str, Any]]:
    """List all completed and incomplete runs in a project directory.

    Parameters
    ----------
    project_dir : str or Path
        Project directory containing runs.jsonl and results.jsonl.

    Returns
    -------
    list of dict
        List of run summary dictionaries.
    """
    proj_path = Path(project_dir)
    runs_file = proj_path / "runs.jsonl"
    results_file = proj_path / "results.jsonl"

    completed_runs = {}
    if runs_file.exists():
        with open(runs_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    completed_runs[rec["run_id"]] = rec

    all_result_run_ids = set()
    if results_file.exists():
        with open(results_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    all_result_run_ids.add(rec["run_id"])

    run_list = []
    # Add completed runs
    for run_id, r in completed_runs.items():
        run_list.append({
            "run_id": run_id,
            "status": "completed",
            "started": r.get("started"),
            "finished": r.get("finished"),
            "dataset": r.get("dataset", {}).get("filename"),
            "fingerprint": r.get("dataset", {}).get("fingerprint"),
            "records_written": r.get("records_written", 0),
        })

    # Add incomplete / interrupted runs (present in results.jsonl but absent from runs.jsonl)
    incomplete_ids = all_result_run_ids - set(completed_runs.keys())
    for run_id in sorted(list(incomplete_ids)):
        run_list.append({
            "run_id": run_id,
            "status": "incomplete",
            "started": None,
            "finished": None,
            "dataset": "unknown",
            "fingerprint": None,
            "records_written": None,
        })

    return run_list


def delete_run(project_dir: str | Path, run_id: str) -> dict[str, Any]:
    """Delete a run from a project directory crash-safely.

    Removes all entries for run_id from results.jsonl and runs.jsonl, and
    deletes its predictions CSV file if present. Handles incomplete runs seamlessly.

    Parameters
    ----------
    project_dir : str or Path
        Project directory.
    run_id : str
        The unique ID of the run to delete.

    Returns
    -------
    dict
        Summary of deleted items.
    """
    proj_path = Path(project_dir)
    results_file = proj_path / "results.jsonl"
    runs_file = proj_path / "runs.jsonl"
    predictions_file = proj_path / "predictions" / f"predictions_{run_id}.csv"

    deleted_results_count = 0
    deleted_run_record = False
    deleted_predictions = False

    # 1. Prune results.jsonl atomically
    if results_file.exists():
        kept_lines = []
        with open(results_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("run_id") == run_id:
                    deleted_results_count += 1
                else:
                    kept_lines.append(line)

        # Atomic write back
        with tempfile.NamedTemporaryFile("w", dir=proj_path, delete=False, encoding="utf-8") as tf:
            tf.writelines(kept_lines)
            temp_path = Path(tf.name)
        os.replace(temp_path, results_file)

    # 2. Prune runs.jsonl atomically
    if runs_file.exists():
        kept_runs = []
        with open(runs_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("run_id") == run_id:
                    deleted_run_record = True
                else:
                    kept_runs.append(line)

        # Atomic write back
        with tempfile.NamedTemporaryFile("w", dir=proj_path, delete=False, encoding="utf-8") as tf:
            tf.writelines(kept_runs)
            temp_path = Path(tf.name)
        os.replace(temp_path, runs_file)

    # 3. Delete predictions file
    if predictions_file.exists():
        predictions_file.unlink()
        deleted_predictions = True

    # 4. Delete saved model files
    models_dir = proj_path / "models"
    deleted_models_count = 0
    if models_dir.exists():
        for mf in list(models_dir.glob(f"{run_id}_*.joblib")):
            try:
                mf.unlink()
                deleted_models_count += 1
            except Exception:
                pass

    return {
        "run_id": run_id,
        "deleted_results_records": deleted_results_count,
        "deleted_run_record": deleted_run_record,
        "deleted_predictions_file": deleted_predictions,
        "deleted_model_files": deleted_models_count,
    }
