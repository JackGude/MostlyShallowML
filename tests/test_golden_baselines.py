"""Automated golden baseline test asserting that frozen fixtures reproduce documented scores."""

import json
from pathlib import Path
import pytest
from dev_data.check_baselines import check_baselines


@pytest.mark.golden
def test_all_dev_data_golden_baselines_reproduce_strictly():
    """Verify that all dev_data YAML configs execute and match golden baselines within 1e-9 tolerance.

    Asserts:
    1. Every YAML configuration in dev_data/ is accounted for in golden_baselines.json.
    2. Strict reconciliation: golden count + execution-only count == total YAML count.
    3. Every fixture fingerprint matches its SHA-256 hash.
    4. Target variances and fold/pooled metric scores match to 1e-9 relative and absolute tolerance.
    """
    dev_dir = Path(__file__).parent.parent / "dev_data"
    golden_file = dev_dir / "golden_baselines.json"

    assert golden_file.exists(), f"Golden baselines file missing: {golden_file}"

    with open(golden_file, "r", encoding="utf-8") as f:
        golden = json.load(f)

    all_yaml_files = sorted(list(dev_dir.glob("*.yaml")))
    golden_configs = set(golden.get("runs", {}).keys())
    yaml_filenames = {yf.name for yf in all_yaml_files}

    # Strict reconciliation assertions directly inside the pytest test
    unaccounted_configs = yaml_filenames - golden_configs
    assert not unaccounted_configs, (
        f"The following YAML configs in dev_data/ are unaccounted for in golden_baselines.json: {sorted(list(unaccounted_configs))}"
    )

    missing_yaml_files = golden_configs - yaml_filenames
    assert not missing_yaml_files, (
        f"golden_baselines.json references configs that do not exist on disk: {sorted(list(missing_yaml_files))}"
    )

    assert len(all_yaml_files) == len(golden_configs), (
        f"Config count mismatch: {len(all_yaml_files)} YAML files vs {len(golden_configs)} golden entries."
    )

    # Execute full verification run across all 16 reference configs
    success = check_baselines(dev_dir=dev_dir, execute_all_configs=True)
    assert success is True, "One or more golden baseline checks failed."
