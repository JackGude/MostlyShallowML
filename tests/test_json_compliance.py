"""Test strict JSON compliance and NaN/Infinity sanitization.

Verifies that all results and runs output files contain strictly compliant JSON
where NaNs and Infinities are serialized as valid JSON null tokens, and that
allow_nan=False is enforced.
"""

import json
import math
import tempfile
from pathlib import Path
import pytest
from mostlyshallowml.results import ResultsWriter, sanitize_for_json


def test_sanitize_for_json_converts_nan_and_inf_to_none():
    """Verify that NaNs and Infinities are converted to None."""
    data = {
        "score_nan": float("nan"),
        "score_inf": float("inf"),
        "score_neginf": float("-inf"),
        "normal_float": 1.23,
        "nested": [float("nan"), 42, {"key": float("inf")}],
    }
    sanitized = sanitize_for_json(data)
    assert sanitized["score_nan"] is None
    assert sanitized["score_inf"] is None
    assert sanitized["score_neginf"] is None
    assert sanitized["normal_float"] == 1.23
    assert sanitized["nested"][0] is None
    assert sanitized["nested"][1] == 42
    assert sanitized["nested"][2]["key"] is None


def test_results_writer_writes_strictly_valid_json_with_nan():
    """Verify that ResultsWriter serializes NaNs as null with allow_nan=False."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        writer = ResultsWriter(tmp_dir, "test_run_123")

        record = {
            "run_id": "test_run_123",
            "model": "ridge",
            "scores": {
                "r2": float("nan"),
                "mse": 0.05,
                "pathological_inf": float("inf"),
            },
        }

        # Should write without error
        writer.append_result(record)

        # File must be readable by strict JSON parsers
        with open(writer.results_file, "r", encoding="utf-8") as f:
            line = f.readline()
            parsed = json.loads(line)
            assert parsed["scores"]["r2"] is None
            assert parsed["scores"]["pathological_inf"] is None
            assert parsed["scores"]["mse"] == 0.05
            assert "NaN" not in line
            assert "Infinity" not in line
