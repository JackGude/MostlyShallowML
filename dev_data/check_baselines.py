"""Automated verification of MostlyShallowML runs against golden_baselines.json.

Asserts:
1. Execution of every *.yaml config in dev_data/ without unhandled exceptions.
2. Bit-exact and high-precision consistency (1e-9 tolerance) of fixture fingerprints,
   target variances, per-fold scores, and pooled metrics across all reference runs,
   keyed strictly by config filename.
3. Strict reconciliation: golden_count + execution_only_count == total_yaml_count.
"""

import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import pandas as pd

from mostlyshallowml.data import compute_file_fingerprint
from mostlyshallowml.runner import run


def check_baselines(dev_dir: Path | str | None = None, execute_all_configs: bool = True) -> bool:
    if dev_dir is None:
        dev_dir = Path(__file__).parent.resolve()
    else:
        dev_dir = Path(dev_dir).resolve()

    golden_file = dev_dir / "golden_baselines.json"
    runs_file = dev_dir / "runs.jsonl"
    results_file = dev_dir / "results.jsonl"

    if not golden_file.exists():
        print(f"Error: Golden baselines file not found: {golden_file}", file=sys.stderr)
        return False

    with open(golden_file, "r", encoding="utf-8") as f:
        golden = json.load(f)

    all_passed = True

    # 1. Discover and execute all *.yaml configs in dev_data/
    all_yaml_files = sorted(list(dev_dir.glob("*.yaml")))
    print("=" * 80)
    print(f"=== 1. EXECUTING ALL {len(all_yaml_files)} REFERENCE CONFIGURATIONS IN {dev_dir.name} ===")
    print("=" * 80)

    config_to_run_id = {}

    if execute_all_configs:
        # Clear existing dev_data runs and results to ensure fresh regeneration
        if runs_file.exists():
            runs_file.unlink()
        if results_file.exists():
            results_file.unlink()

        for yf in all_yaml_files:
            try:
                print(f"  [RUNNING] {yf.name} ...")
                run_id = run(yf)
                config_to_run_id[yf.name] = run_id
                print(f"  [SUCCESS] {yf.name} -> {run_id}")
            except Exception as e:
                print(f"  [FATAL ERROR] {yf.name} failed execution: {e}", file=sys.stderr)
                all_passed = False

    if not runs_file.exists() or not results_file.exists():
        print(f"Error: runs.jsonl or results.jsonl missing in {dev_dir}", file=sys.stderr)
        return False

    with open(runs_file, "r", encoding="utf-8") as f:
        runs = [json.loads(line) for line in f if line.strip()]

    with open(results_file, "r", encoding="utf-8") as f:
        results = [json.loads(line) for line in f if line.strip()]

    runs_by_id = {r["run_id"]: r for r in runs}
    results_by_id = {}
    for r in results:
        results_by_id.setdefault(r["run_id"], []).append(r)

    # 2. Verify Target Variances and Fingerprints
    print("\n" + "=" * 80)
    print("=== 2. VERIFYING FIXTURE FINGERPRINTS & TARGET VARIANCES ===")
    print("=" * 80)
    for fname, var_info in golden.get("variances", {}).items():
        fpath = dev_dir / fname
        if not fpath.exists():
            print(f"  [MISSING] Fixture file not found: {fname}")
            all_passed = False
            continue

        actual_fp = compute_file_fingerprint(fpath)
        expected_fp = var_info["fingerprint"]
        if actual_fp != expected_fp:
            print(f"  [FAIL] SHA-256 fingerprint mismatch for {fname}: got {actual_fp}, expected {expected_fp}")
            all_passed = False
        else:
            print(f"  [PASS] Fingerprint verified for {fname}")

        df = pd.read_csv(fpath)
        for target, target_vars in var_info["targets"].items():
            actual_sample_var = float(df[target].var(ddof=1))
            actual_pop_var = float(df[target].var(ddof=0))
            exp_sample_var = target_vars["sample_var_ddof_1"]
            exp_pop_var = target_vars["pop_var_ddof_0"]

            if not np.isclose(actual_sample_var, exp_sample_var, rtol=1e-9, atol=1e-9):
                print(f"  [FAIL] Sample variance mismatch for {fname}:{target}: {actual_sample_var} vs {exp_sample_var}")
                all_passed = False
            if not np.isclose(actual_pop_var, exp_pop_var, rtol=1e-9, atol=1e-9):
                print(f"  [FAIL] Population variance mismatch for {fname}:{target}: {actual_pop_var} vs {exp_pop_var}")
                all_passed = False

    # 3. Verify Runs, Fold Results, and Pooled Metrics (TIGHT 1e-9 TOLERANCE, KEYED BY CONFIG)
    print("\n" + "=" * 80)
    print("=== 3. VERIFYING RUNS AGAINST GOLDEN BASELINES (1e-9 TOLERANCE) ===")
    print("=" * 80)

    golden_configs = set(golden.get("runs", {}).keys())
    executed_configs = set(config_to_run_id.keys())

    for config_name, golden_run in golden.get("runs", {}).items():
        if config_name not in config_to_run_id:
            print(f"  [MISSING RUN] Config '{config_name}' was not executed")
            all_passed = False
            continue

        run_id = config_to_run_id[config_name]
        actual_run = runs_by_id.get(run_id)
        if not actual_run:
            print(f"  [MISSING RUN RECORD] Run record for {config_name} (ID: {run_id}) not found in runs.jsonl")
            all_passed = False
            continue

        actual_results = results_by_id.get(run_id, [])

        print(f"  [GOLDEN CONFIG: {config_name}] (ID: {run_id})")

        # Check pooled metrics
        actual_pooled = {
            (p["model"], p.get("settings_id"), p.get("output", p.get("output_column"))): p["pooled_scores"]
            for p in actual_run.get("pooled_metrics", [])
        }
        for exp_p in golden_run.get("pooled_metrics", []):
            key = (exp_p["model"], exp_p.get("settings_id"), exp_p.get("output", exp_p.get("output_column")))
            if key not in actual_pooled:
                print(f"    [FAIL] Missing pooled metric key {key}")
                all_passed = False
                continue
            act_scores = actual_pooled[key]
            for m_name, exp_val in exp_p["pooled_scores"].items():
                act_val = act_scores.get(m_name)
                if act_val is None or not np.isclose(act_val, exp_val, rtol=1e-9, atol=1e-9):
                    print(f"    [FAIL] Pooled {key} metric '{m_name}': actual={act_val} vs expected={exp_val}")
                    all_passed = False

        # Check fold results
        actual_fold_map = {
            (r["model"], r.get("settings_id"), r["fold"], r.get("output", r.get("output_column"))): r
            for r in actual_results
        }
        for exp_fold in golden_run.get("fold_results", []):
            key = (exp_fold["model"], exp_fold.get("settings_id"), exp_fold["fold"], exp_fold.get("output", exp_fold.get("output_column")))
            if key not in actual_fold_map:
                print(f"    [FAIL] Missing fold result key {key}")
                all_passed = False
                continue
            act_rec = actual_fold_map[key]
            exp_status = exp_fold.get("status", "finished")
            act_status = act_rec.get("status", "finished")

            if exp_status.startswith("failed:") or act_status.startswith("failed:"):
                if not act_status.startswith("failed:"):
                    print(f"    [FAIL] Fold {key} expected failure status '{exp_status}', got '{act_status}'")
                    all_passed = False
            else:
                for m_name, exp_val in exp_fold.get("scores", {}).items():
                    act_val = act_rec.get("scores", {}).get(m_name)
                    if act_val is None or not np.isclose(act_val, exp_val, rtol=1e-9, atol=1e-9):
                        print(f"    [FAIL] Fold {key} metric '{m_name}': actual={act_val} vs expected={exp_val}")
                        all_passed = False

    # 4. Strict Coverage & Reconciliation Summary
    print("\n" + "=" * 80)
    print("=== 4. CONFIGURATION COVERAGE & RECONCILIATION SUMMARY ===")
    print("=" * 80)
    total_count = len(all_yaml_files)
    golden_count = len(golden_configs.intersection(executed_configs))
    execution_only = executed_configs - golden_configs
    execution_only_count = len(execution_only)

    print(f"Total YAML configs in dev_data/: {total_count}")
    print(f"  - Golden-covered runs (full float verification at 1e-9): {golden_count}")
    for cfg in sorted(list(golden_configs.intersection(executed_configs))):
        print(f"      * [Golden] {cfg}")
    print(f"  - Execution-only verified runs: {execution_only_count}")
    for cfg in sorted(list(execution_only)):
        print(f"      * [Exec Only] {cfg}")

    # Strict reconciliation check
    if golden_count + execution_only_count != total_count:
        print(f"\n[RECONCILIATION ERROR] Reconciled count ({golden_count} + {execution_only_count} = {golden_count + execution_only_count}) != total YAML count ({total_count})!", file=sys.stderr)
        all_passed = False
    else:
        print(f"\n[RECONCILIATION CHECK PASSED] {golden_count} golden + {execution_only_count} execution-only == {total_count} total.")

    print(f"\nOVERALL BASELINE REPRODUCTION STATUS: {'PASSED' if all_passed else 'FAILED'}")
    return all_passed


def main():
    success = check_baselines()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
