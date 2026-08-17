"""Persistence for run metadata, fold results, and per-sample predictions.

Formats:
- runs.jsonl: One record per completed run, written when the run ends.
- results.jsonl: One record per model, settings combination, fold, and output. Appended as work completes.
- predictions/predictions_<run_id>.csv: Per-sample actual vs predicted values for the run.
"""

import csv
import json
import math
from pathlib import Path
from typing import Any
import numpy as np
import sklearn
import mostlyshallowml


def sanitize_for_json(data: Any) -> Any:
    """Recursively convert NaNs and Infinities to None for strict JSON compliance.

    Standard JSON does not support NaN, Infinity, or -Infinity. Converting them
    to None produces valid JSON 'null' values.
    """
    if isinstance(data, dict):
        return {k: sanitize_for_json(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [sanitize_for_json(v) for v in data]
    elif isinstance(data, (float, np.floating)):
        if math.isnan(data) or math.isinf(data):
            return None
        return float(data)
    elif isinstance(data, (int, np.integer)):
        return int(data)
    return data


class ResultsWriter:
    """Manages appending fold records, writing per-sample predictions, and recording run completion."""

    def __init__(self, project_dir: str | Path, run_id: str):
        self.project_dir = Path(project_dir)
        self.run_id = run_id

        self.runs_file = self.project_dir / "runs.jsonl"
        self.results_file = self.project_dir / "results.jsonl"
        self.predictions_dir = self.project_dir / "predictions"
        self.predictions_dir.mkdir(parents=True, exist_ok=True)
        self.predictions_file = self.predictions_dir / f"predictions_{self.run_id}.csv"

        self._init_predictions_file()

    def _init_predictions_file(self):
        """Initialize predictions CSV header if file does not exist."""
        if not self.predictions_file.exists():
            with open(self.predictions_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "run_id",
                    "model",
                    "settings_id",
                    "fold",
                    "output_column",
                    "sample_id",
                    "group_value",
                    "actual",
                    "predicted",
                ])

    def append_result(self, record: dict):
        """Append a single fold result record to results.jsonl.

        Uses allow_nan=False to ensure strict JSON standard compliance.
        """
        clean_record = sanitize_for_json(record)
        with open(self.results_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(clean_record, allow_nan=False) + "\n")

    def append_predictions(self, rows: list[dict]):
        """Append sample prediction rows to the run predictions CSV file.

        Each row dict must contain:
        model, settings_id, fold, output_column, sample_id, group_value, actual, predicted
        """
        if not rows:
            return
        with open(self.predictions_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for r in rows:
                writer.writerow([
                    self.run_id,
                    r["model"],
                    r["settings_id"],
                    r["fold"],
                    r["output_column"],
                    r["sample_id"],
                    r.get("group_value", ""),
                    r["actual"],
                    r["predicted"],
                ])

    def write_run_record(
        self,
        started: str,
        finished: str,
        config: dict,
        dataset_info: dict,
        split_info: dict,
        seed: int,
        records_expected: int,
        records_written: int,
        pooled_metrics: list[dict] | None = None,
    ):
        """Append a run completion record to runs.jsonl.

        Uses allow_nan=False to ensure strict JSON standard compliance.
        """
        run_record = {
            "run_id": self.run_id,
            "started": started,
            "finished": finished,
            "config": config,
            "dataset": dataset_info,
            "split": split_info,
            "seed": seed,
            "library_versions": {
                "scikit_learn": sklearn.__version__,
                "mostlyshallowml": mostlyshallowml.__version__,
            },
            "records_expected": records_expected,
            "records_written": records_written,
        }
        if pooled_metrics is not None:
            run_record["pooled_metrics"] = pooled_metrics

        clean_record = sanitize_for_json(run_record)
        with open(self.runs_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(clean_record, allow_nan=False) + "\n")
