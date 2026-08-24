"""Automated verification of MostlyShallowML runs against golden_baselines.json.

Asserts bit-exact and high-precision consistency of fixture fingerprints,
target variances, per-fold scores, and pooled metrics across all reference runs.
"""

import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import pandas as pd

from mostlyshallowml.data import compute_file_fingerprint


def check_baselines(dev_dir: Path | str | None = None) -> bool:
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

    if not runs_file.exists() or not results_file.exists():
        print(f"Error: runs.jsonl or results.jsonl missing in {dev_dir}", file=sys.stderr)
        return False

    with open(runs_file, "r", encoding="utf-8") as f:
        runs = [json.loads(line) for line in f if line.strip()]

    with open(results_file, "r", encoding="utf-8") as f:
        results = [json.loads(line) for line in f if line.strip()]

    runs_by_label = {r["config"]["run"]["label"]: r for r in runs if "label" in r.get("config", {}).get("run", {})}
    results_by_run = {}
    for r in results:
        results_by_run.setdefault(r["run_id"], []).append(r)

    all_passed = True

    # 1. Verify Target Variances and Fingerprints
    print("=== 1. VERIFYING FIXTURE FINGERPRINTS & TARGET VARIANCES ===")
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

            if not np.isclose(actual_sample_var, exp_sample_var, rtol=1e-7):
                print(f"  [FAIL] Sample variance mismatch for {fname}:{target}: {actual_sample_var} vs {exp_sample_var}")
                all_passed = False
            if not np.isclose(actual_pop_var, exp_pop_var, rtol=1e-7):
                print(f"  [FAIL] Population variance mismatch for {fname}:{target}: {actual_pop_var} vs {exp_pop_var}")
                all_passed = False

    # 2. Verify Runs, Fold Results, and Pooled Metrics
    print("\n=== 2. VERIFYING RUNS AGAINST GOLDEN BASELINES ===")
    for lbl, golden_run in golden.get("runs", {}).items():
        if lbl not in runs_by_label:
            print(f"  [MISSING RUN] Run with label '{lbl}' not found in runs.jsonl")
            all_passed = False
            continue

        actual_run = runs_by_label[lbl]
        run_id = actual_run["run_id"]
        actual_results = results_by_run.get(run_id, [])

        print(f"  [RUN: {lbl}] (ID: {run_id})")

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
                if act_val is None or not np.isclose(act_val, exp_val, rtol=1e-6, atol=1e-6):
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
                    if act_val is None or not np.isclose(act_val, exp_val, rtol=1e-6, atol=1e-6):
                        print(f"    [FAIL] Fold {key} metric '{m_name}': actual={act_val} vs expected={exp_val}")
                        all_passed = False

    print(f"\nOVERALL BASELINE REPRODUCTION STATUS: {'PASSED' if all_passed else 'FAILED'}")
    return all_passed


def main():
    success = check_baselines()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
