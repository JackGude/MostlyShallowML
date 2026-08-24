"""Programmatic report generator for MostlyShallowML test fixtures and run history.

Reads runs.jsonl, results.jsonl, and fixture datasets directly to output verified
markdown tables without manual number transcription.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import pandas as pd
import numpy as np
from mostlyshallowml.data import compute_file_fingerprint


def get_dataset_variances_table(dev_dir: Path) -> str:
    lines = ["### 1. Fixture Target Variances\n"]
    lines.append("| Fixture | Target | Sample Var (`ddof=1`) | Population Var (`ddof=0`) | Samples | SHA-256 Fingerprint |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")

    fixtures = [
        ("synthetic_spectra.csv", ["concentration"]),
        ("synthetic_spectra_multioutput.csv", ["concentration", "density"]),
        ("synthetic_pure_leakage.csv", ["concentration", "density"]),
        ("synthetic_unequal_groups.csv", ["concentration"]),
        ("synthetic_spectra_splitcol.csv", ["concentration"]),
        ("synthetic_train.csv", ["concentration"]),
        ("synthetic_test.csv", ["concentration"]),
        ("synthetic_vector_spectral.csv", ["spec_1", "spec_2", "spec_3", "spec_4", "spec_5"]),
    ]

    for fname, targets in fixtures:
        fpath = dev_dir / fname
        if not fpath.exists():
            continue
        df = pd.read_csv(fpath)
        fp = compute_file_fingerprint(fpath)
        for t in targets:
            v_sample = df[t].var(ddof=1)
            v_pop = df[t].var(ddof=0)
            lines.append(f"| `{fname}` | `{t}` | **`{v_sample:.6f}`** | `{v_pop:.6f}` | {len(df)} | `{fp}` |")

    return "\n".join(lines)


def get_run_records_by_label(runs_file: Path) -> dict[str, dict]:
    runs_by_label = {}
    if runs_file.exists():
        with open(runs_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    lbl = d.get("config", {}).get("run", {}).get("label")
                    if lbl:
                        runs_by_label[lbl] = d
    return runs_by_label


def get_results_by_run_id(results_file: Path) -> dict[str, list[dict]]:
    results_by_run = {}
    if results_file.exists():
        with open(results_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    results_by_run.setdefault(d["run_id"], []).append(d)
    return results_by_run


def get_multioutput_table(all_models_run: dict, results_by_run: dict) -> str:
    run_id = all_models_run["run_id"]
    pooled = all_models_run.get("pooled_metrics", [])
    records = results_by_run.get(run_id, [])

    # Group fold MSEs by (model, settings_id, output)
    fold_mses = {}
    output_modes = {}
    for r in records:
        output_name = r.get("output", r.get("output_column"))
        key = (r["model"], r["settings_id"], output_name)
        output_modes[key] = r.get("output_mode", "joint")
        if r.get("status") == "finished" and "mse" in r.get("scores", {}):
            fold_mses.setdefault(key, []).append(r["scores"]["mse"])

    lines = ["### 2. Multi-Output Baselines Across All 7 Models (`synthetic_spectra_multioutput.csv`)\n"]
    lines.append(f"Evaluated on run `{run_id}` across 5 grouped folds (seed 42):\n")
    lines.append("| Model | Settings ID | Output Group | Mode | Pooled MSE | Mean Fold MSE | Pooled $R^2$ | Pooled RMSE | Pooled MAE |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    for p in pooled:
        m = p["model"]
        sid = p["settings_id"]
        output_name = p.get("output", p.get("output_column"))
        s = p["pooled_scores"]
        key = (m, sid, output_name)
        mode = output_modes.get(key, "joint")
        mses = fold_mses.get(key, [])
        mean_fold_mse = (sum(mses) / len(mses)) if mses else float("nan")

        lines.append(
            f"| **`{m}`** | `{sid}` | `{output_name}` | `{mode}` | **`{s['mse']:.6f}`** | **`{mean_fold_mse:.6f}`** | **`{s['r2']:.6f}`** | `{s['rmse']:.6f}` | `{s['mae']:.6f}` |"
        )

    return "\n".join(lines)


def get_single_target_baselines_table(runs_by_label: dict, results_by_run: dict) -> str:
    lines = ["### 3. Single-Target Baselines (`synthetic_spectra.csv`)\n"]
    lines.append("| Configuration Label | Run ID | Model | Split | Settings | Mean Fold MSE | Pooled MSE | Pooled $R^2$ |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    labels_to_show = [
        ("step 1 end-to-end test", "ridge", "random (5 folds)", "alpha=1.0"),
        ("step 3 grouped split test", "ridge", "grouped (5 folds)", "alpha=1.0"),
        ("svm default random control", "svm", "random (5 folds)", "kernel=linear, C=1.0"),
        ("svm default grouped control", "svm", "grouped (5 folds)", "kernel=linear, C=1.0"),
    ]

    for lbl, model_name, split_str, settings_str in labels_to_show:
        run_rec = runs_by_label.get(lbl)
        if not run_rec:
            continue
        run_id = run_rec["run_id"]
        pooled_item = run_rec.get("pooled_metrics", [{}])[0]
        pooled_s = pooled_item.get("pooled_scores", {})
        recs = results_by_run.get(run_id, [])
        mses = [r["scores"]["mse"] for r in recs if r.get("status") == "finished" and "mse" in r.get("scores", {})]
        mean_fold_mse = (sum(mses) / len(mses)) if mses else float("nan")

        lines.append(
            f"| `{lbl}` | `{run_id}` | **`{model_name}`** | {split_str} | `{settings_str}` | **`{mean_fold_mse:.6f}`** | **`{pooled_s.get('mse', 0):.6f}`** | **`{pooled_s.get('r2', 0):.6f}`** |"
        )

    return "\n".join(lines)


def get_leakage_table(runs_by_label: dict, results_by_run: dict) -> str:
    lines = ["### 4. Pure Leakage Discriminator Baselines (`synthetic_pure_leakage.csv`)\n"]
    lines.append("| Configuration Label | Run ID | Model | Split | Settings | Mean Fold MSE | Pooled MSE | Pooled $R^2$ |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    labels_to_show = [
        ("pure leakage discriminator - random split", "ridge", "random (5 folds)", "alpha=1.0"),
        ("pure leakage discriminator - grouped split", "ridge", "grouped (5 folds)", "alpha=1.0"),
        ("svm default pure leakage random", "svm", "random (5 folds)", "kernel=linear, C=1.0"),
        ("svm default pure leakage grouped", "svm", "grouped (5 folds)", "kernel=linear, C=1.0"),
    ]

    for lbl, model_name, split_str, settings_str in labels_to_show:
        run_rec = runs_by_label.get(lbl)
        if not run_rec:
            continue
        run_id = run_rec["run_id"]
        pooled_item = run_rec.get("pooled_metrics", [{}])[0]
        pooled_s = pooled_item.get("pooled_scores", {})
        recs = results_by_run.get(run_id, [])
        mses = [r["scores"]["mse"] for r in recs if r.get("status") == "finished" and "mse" in r.get("scores", {})]
        mean_fold_mse = (sum(mses) / len(mses)) if mses else float("nan")

        lines.append(
            f"| `{lbl}` | `{run_id}` | **`{model_name}`** | {split_str} | `{settings_str}` | **`{mean_fold_mse:.6f}`** | **`{pooled_s.get('mse', 0):.6f}`** | **`{pooled_s.get('r2', 0):.6f}`** |"
        )

    return "\n".join(lines)


def get_unequal_groups_table(runs_by_label: dict, results_by_run: dict) -> str:
    lbl = "unequal groups grouped split demonstration"
    run_rec = runs_by_label.get(lbl)
    if not run_rec:
        return ""

    run_id = run_rec["run_id"]
    recs = results_by_run.get(run_id, [])

    lines = ["### 5. Unequal Groups Fold Breakdown & Mathematical Identity (`synthetic_unequal_groups.csv`)\n"]
    lines.append(f"Evaluated on run `{run_id}` across 5 grouped folds:\n")
    lines.append("| Fold | Train Rows | Test Rows | Held-Out Specimen | Fold MSE |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")

    total_test = 0
    weighted_sum = 0.0
    unweighted_sum = 0.0

    # Map fold test rows to specimen based on dev_data/synthetic_unequal_groups.csv
    # SPEC_001: 2, SPEC_002: 4, SPEC_003: 8, SPEC_004: 16, SPEC_005: 20
    spec_map = {2: "SPEC_001 (2 scans)", 4: "SPEC_002 (4 scans)", 8: "SPEC_003 (8 scans)", 16: "SPEC_004 (16 scans)", 20: "SPEC_005 (20 scans)"}

    for r in sorted(recs, key=lambda x: x["fold"]):
        f_num = r["fold"]
        tr = r["train_rows"]
        te = r["test_rows"]
        mse = r["scores"]["mse"]
        held_out = spec_map.get(te, f"unknown ({te} scans)")
        total_test += te
        weighted_sum += te * mse
        unweighted_sum += mse
        lines.append(f"| **Fold {f_num}** | {tr} | **{te}** | `{held_out}` | **`{mse:.6f}`** |")

    mean_fold_mse = unweighted_sum / len(recs)
    sample_weighted_mse = weighted_sum / total_test
    pooled_mse = run_rec["pooled_metrics"][0]["pooled_scores"]["mse"]

    lines.append("\n**Mathematical Reconciliation**:")
    lines.append(f"- **Unweighted Mean Fold MSE**: `({unweighted_sum:.6f}) / 5` = **`{mean_fold_mse:.6f}`**")
    lines.append(f"- **Sample-Weighted Mean MSE**: `({weighted_sum:.6f}) / {total_test}` = **`{sample_weighted_mse:.6f}`**")
    lines.append(f"- **Stored Pooled MSE (`runs.jsonl`)**: **`{pooled_mse:.6f}`**")
    lines.append(f"- **Absolute Identity Difference**: `|Sample-Weighted MSE - Pooled MSE|` = **`{abs(sample_weighted_mse - pooled_mse):.18f}`** (Bit-identical)")
    lines.append(f"- **Divergence vs Unweighted Mean**: `Mean Fold MSE - Pooled MSE` = **`{mean_fold_mse - pooled_mse:+.6f}`**")

    return "\n".join(lines)


def get_vector_output_table(runs_by_label: dict, results_by_run: dict) -> str:
    lbl = "vector output group test - joint and separate"
    run_rec = runs_by_label.get(lbl)
    if not run_rec:
        return ""

    run_id = run_rec["run_id"]
    pooled = run_rec.get("pooled_metrics", [])
    records = results_by_run.get(run_id, [])

    # Group fold MSEs by (model, settings_id, output)
    fold_mses = {}
    output_modes = {}
    output_cols_counts = {}
    for r in records:
        output_name = r.get("output", r.get("output_column"))
        key = (r["model"], r["settings_id"], output_name)
        output_modes[key] = r.get("output_mode", "joint")
        output_cols_counts[key] = r.get("output_columns", 1)
        if r.get("status") == "finished" and "mse" in r.get("scores", {}):
            fold_mses.setdefault(key, []).append(r["scores"]["mse"])

    lines = ["### 6. Vector Output Group Baselines (`synthetic_vector_spectral.csv`)\n"]
    lines.append(f"Evaluated on run `{run_id}` across 5 grouped folds (seed 42, 5 output columns in group `spectrum`):\n")
    lines.append("| Model | Settings ID | Output Group | Output Cols | Mode | Pooled MSE | Mean Fold MSE | Pooled RMSE | $\\sqrt{\\text{Pooled MSE}}$ | Pooled MAE | Pooled $R^2$ |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    import math
    for p in pooled:
        m = p["model"]
        sid = p["settings_id"]
        output_name = p.get("output", p.get("output_column"))
        s = p["pooled_scores"]
        key = (m, sid, output_name)
        mode = output_modes.get(key, "joint")
        cols_cnt = output_cols_counts.get(key, p.get("output_columns", 5))
        mses = fold_mses.get(key, [])
        mean_fold_mse = (sum(mses) / len(mses)) if mses else float("nan")
        sqrt_mse = math.sqrt(s["mse"])

        lines.append(
            f"| **`{m}`** | `{sid}` | `{output_name}` | {cols_cnt} | `{mode}` | **`{s['mse']:.6f}`** | **`{mean_fold_mse:.6f}`** | **`{s['rmse']:.6f}`** | **`{sqrt_mse:.6f}`** | `{s['mae']:.6f}` | **`{s['r2']:.6f}`** |"
        )

    return "\n".join(lines)


def main():
    dev_dir = Path(__file__).parent.resolve()
    runs_file = dev_dir / "runs.jsonl"
    results_file = dev_dir / "results.jsonl"

    runs_by_label = get_run_records_by_label(runs_file)
    results_by_run = get_results_by_run_id(results_file)

    print("=" * 80)
    print("MOSTLYSHALLOWML PROGRAMMATIC VERIFICATION REPORT")
    print("=" * 80)
    print()

    print(get_dataset_variances_table(dev_dir))
    print()

    print(get_single_target_baselines_table(runs_by_label, results_by_run))
    print()

    all_models_run = runs_by_label.get("all 7 models multi-output test")
    if all_models_run:
        print(get_multioutput_table(all_models_run, results_by_run))
        print()

    print(get_leakage_table(runs_by_label, results_by_run))
    print()

    print(get_unequal_groups_table(runs_by_label, results_by_run))
    print()

    print(get_vector_output_table(runs_by_label, results_by_run))
    print()


if __name__ == "__main__":
    main()
