# MostlyShallowML

Classical tabular regression and classification runner designed for rigorous scientific validation, non-leaking cross-validation, and leak-proof benchmark comparisons.

---

## 1. Execution Environment

- **Python Environment**: Local virtual environment (`.venv`) using Python 3.12 (`Python 3.12.3`).
- **Installed Dependencies (`pip freeze`)**:
  ```text
  colorama==0.4.6
  et_xmlfile==2.0.0
  iniconfig==2.3.0
  joblib==1.5.3
  narwhals==2.25.0
  numpy==2.5.2
  openpyxl==3.1.5
  packaging==26.3
  pandas==3.0.5
  pluggy==1.6.0
  Pygments==2.21.0
  pytest==9.1.1
  python-dateutil==2.9.0.post0
  PyYAML==6.0.3
  scikit-learn==1.9.0
  scipy==1.18.0
  six==1.17.0
  threadpoolctl==3.6.0
  tzdata==2026.3
  ```

---

## 2. Frozen Reference Fixtures & Official Baselines

All dev fixtures are **strictly immutable reference files**. Never edit or regenerate these files in place. If a new experimental setup or target is needed, create a new file with a distinct filename.

> [!NOTE]
> In v0.5, `dev_data/config_multioutput_sweep.yaml` was committed referencing `synthetic_spectra.csv` while requesting `[concentration, density]`, which caused an upfront validation failure because `synthetic_spectra.csv` is a single-target fixture. In v0.6, this config was corrected to point to `synthetic_spectra_multioutput.csv`.

### A. Complete Reference Fixture Inventory
| Fixture Filename | Rows | Cols | SHA-256 Fingerprint | Purpose & Description |
| :--- | :--- | :--- | :--- | :--- |
| `dev_data/synthetic_spectra.csv` | 50 | 11 | `76cf3ca9023574c533aa74dd9142dfa7bb1f936a6c50f5c346143e0d0ce43405` | Single-target control baseline (`concentration`) for random and grouped cross-validation. |
| `dev_data/synthetic_spectra_multioutput.csv` | 50 | 12 | `6820cbc6a4af163922a191c773300173fb1802dfee63055094148113723e77ff` | Multi-target control baseline (`concentration` and `density`) for joint and separate multi-output regression. |
| `dev_data/synthetic_pure_leakage.csv` | 50 | 12 | `bb4c91d0625f3b1567ec6e3764d641df0d839a99a038377bedea57ea924606c0` | Pure leakage discriminator fixture (random targets with strong specimen spectral fingerprint to detect group leakage). |
| `dev_data/synthetic_unequal_groups.csv` | 50 | 11 | `8b893037c4dd6ec348d254399961297eb5ee83ee0af24ae9085a7685b080b1a6` | Unequal group sizes fixture (scan counts 2, 4, 8, 16, 20; demonstrates divergence between unweighted fold-mean and sample-weighted pooled MSE). |
| `dev_data/synthetic_spectra_splitcol.csv` | 50 | 12 | `fd1f96aaddfd53b70f30ee741fbb40915b39dc784f32356ae1fe666e569e36cf` | Predefined split indicator column fixture (uses `is_test` boolean column to partition train vs held-out test). |
| `dev_data/synthetic_train.csv` | 40 | 11 | `5030b150d55f47a1f2713eb8b4ad8d6ccf99e09524367258ed89f1f28a73b329` | Predefined split primary training file fixture (40 training rows across 8 specimens). |
| `dev_data/synthetic_test.csv` | 10 | 11 | `f71a39edd95b0b6b36ef628b0d8ce2d5cc43ea5bdc16b5b4abc9ebd5893e232a` | Predefined split secondary test file fixture (10 held-out test rows across 2 specimens). |
| `dev_data/synthetic_vector_spectral.csv` | 50 | 10 | `809f408b0c844630701edceb2f05caaf4efbb555905c0db0a26e54e4e6905301` | Multi-column spectral group fixture containing a flat baseline channel (`spec_5`) to verify robust flattened-$R^2$ calculation. |

### B. Target Variances
| Fixture | Target | Sample Var (`ddof=1`) | Population Var (`ddof=0`) |
| :--- | :--- | :--- | :--- |
| `synthetic_spectra.csv` | `concentration` | **`140.589108`** | `137.777325` |
| `synthetic_spectra_multioutput.csv` | `concentration` | **`87.532500`** | `85.781850` |
| `synthetic_spectra_multioutput.csv` | `density` | **`1.149030`** | `1.126050` |
| `synthetic_pure_leakage.csv` | `concentration` | **`206.313075`** | `202.186813` |
| `synthetic_pure_leakage.csv` | `density` | **`1.345852`** | `1.318935` |
| `synthetic_unequal_groups.csv` | `concentration` | **`23.380774`** | `22.913159` |

### C. Single-Target Baselines (`synthetic_spectra.csv`)
| Model | Split (5 Folds, Seed 42) | Settings | Mean Fold MSE | Pooled MSE | Pooled $R^2$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`ridge`** | Random | `alpha: 1.0` | **`0.050667`** | **`0.050667`** | **`0.999632`** |
| **`ridge`** | Grouped (`specimen_id`) | `alpha: 1.0` | **`0.119219`** | **`0.119219`** | **`0.999135`** |
| **`svm`** | Random | `kernel: linear, C: 1.0` | **`0.038954`** | **`0.038954`** | **`0.999717`** |
| **`svm`** | Grouped (`specimen_id`) | `kernel: linear, C: 1.0` | **`0.123502`** | **`0.123502`** | **`0.999104`** |

### D. Multi-Output Baselines (`synthetic_spectra_multioutput.csv`, Grouped Split)
| Model | Settings ID | Output | Mode | Pooled MSE | Mean Fold MSE | Pooled $R^2$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`linear_regression`** | `9fa6dea9d7f0` | `concentration` | `joint` | **`1.393053`** | **`1.393053`** | **`0.983761`** |
| **`linear_regression`** | `9fa6dea9d7f0` | `density` | `joint` | **`0.023078`** | **`0.023078`** | **`0.979506`** |
| **`ridge`** | `f476e6931c31` | `concentration` | `joint` | **`0.441470`** | **`0.441470`** | **`0.994854`** |
| **`ridge`** | `f476e6931c31` | `density` | `joint` | **`0.025186`** | **`0.025186`** | **`0.977633`** |
| **`lasso`** | `74233578f9c6` | `concentration` | `joint` | **`0.559639`** | **`0.559639`** | **`0.993476`** |
| **`lasso`** | `74233578f9c6` | `density` | `joint` | **`0.026082`** | **`0.026082`** | **`0.976838`** |
| **`pls`** | `c1742d74ed56` | `concentration` | `joint` | **`0.524398`** | **`0.524398`** | **`0.993887`** |
| **`pls`** | `c1742d74ed56` | `density` | `joint` | **`0.008032`** | **`0.008032`** | **`0.992867`** |
| **`svm`** | `a42f8f76e4da` | `concentration` | `separate` | **`0.492639`** | **`0.492639`** | **`0.994257`** |
| **`svm`** | `a42f8f76e4da` | `density` | `separate` | **`0.018666`** | **`0.018666`** | **`0.983424`** |
| **`random_forest`** | `452e1d5f1492` | `concentration` | `separate` | **`34.777034`** | **`34.777034`** | **`0.594587`** |
| **`random_forest`** | `452e1d5f1492` | `density` | `separate` | **`0.452949`** | **`0.452949`** | **`0.597754`** |
| **`gradient_boosting`** | `889db82f83ed` | `concentration` | `separate` | **`35.346498`** | **`35.346498`** | **`0.587949`** |
| **`gradient_boosting`** | `889db82f83ed` | `density` | `separate` | **`0.437238`** | **`0.437238`** | **`0.611706`** |

### E. Predefined-Split Baselines
| Split Configuration | Primary Fixture | Secondary Fixture | Model | Settings | Held-Out Test MSE |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Predefined column (`is_test`) | `synthetic_spectra_splitcol.csv` | N/A | `ridge` | `alpha: 1.0` | **`0.010662`** |
| Predefined file | `synthetic_train.csv` | `synthetic_test.csv` | `ridge` | `alpha: 1.0` | **`0.010662`** |

### F. Unequal Groups Demonstration (`synthetic_unequal_groups.csv`)
- Demonstrates why **Pooled MSE** is the required aggregate on real data with unequal scan counts:
  - **Mean Fold MSE (Unweighted)**: **`0.148477`**
  - **Pooled MSE (Sample-Weighted)**: **`0.132265`**
  - **Divergence**: **`+0.016211`**

---

---

## 3. Version 0.6 Features & Architecture

### A. Output Groups & Wide Prediction Formatting
- **Output Groups**: Output columns sharing physical units (e.g. 121 wavelength channels of a spectrum) are declared as named groups via string lists, globs (`"lcp_*"`), or group dictionaries.
- **Wide Prediction Files**: Predictions are saved in wide CSV format (`predictions/predictions_{run_id}.csv`) containing `sample_id`, `group_value`, `actual_<col>`, and `predicted_<col>` columns, with rows ordered per sample.
- **Group Metric Scoring**: Error metrics (MSE, RMSE, MAE) are evaluated over all flattened cells in the group, preserving the mathematical identity $\text{RMSE} = \sqrt{\text{MSE}}$. Normalized metrics ($R^2$) use **variance-weighted multi-output aggregation** ($1 - \sum_j \text{SSE}_j / \sum_j \text{SStot}_j$), measuring each column against its own mean to prevent between-column offset inflation while suppressing flat baseline channels.

### B. Cost & Runtime Estimation
- **Upfront Cost Reporting**: Before execution begins, the runner reports exact settings combinations, cross-validation folds, output groups, total records, and total model fit counts, alerting if total fits $\ge 100$.
- **Separate-Mode Alerts**: Explicitly flags when separate per-column models (SVM, Random Forest, Gradient Boosting) will fit $K$ models per fold.
- **Earned Runtime Projections**: After the first fold completes for each model family, measured runtime per fit is used to project remaining family time and total remaining run time.

### C. Opt-In Model Saving & Storage Projections
- **Opt-In by Default**: Model saving defaults to disabled (`run.save_models: false`) to prevent disk exhaustion when thousands of CV fold models are trained in separate mode across wide spectra.
- **Artifact Shapes**: Joint models serialize a single `sklearn.pipeline.Pipeline`; separate-mode models serialize a `list[Pipeline]` (one per output channel).
- **Storage Reporting**: When enabled, the runner measures the first serialized model file and projects total storage usage, alerting if projected disk usage exceeds 1 GB.
- **Pruning Lifecycle**: `delete_run()` automatically purges all saved `.joblib` files associated with the run ID.

### D. Automated Golden Baseline Verification
- [`dev_data/golden_baselines.json`](dev_data/golden_baselines.json) captures full 64-bit IEEE float baselines for all 16 reference YAML configs.
- Standalone verification script: `python dev_data/check_baselines.py` (asserts fixture fingerprints, target variances, fold scores, and strict coverage reconciliation at $10^{-9}$ tolerance).
- Integrated into the pytest test suite via [`tests/test_golden_baselines.py`](tests/test_golden_baselines.py) with marker `@pytest.mark.golden`.

---

## 4. Command-Line Interface

```bash
# Execute training run defined by config YAML
python -m mostlyshallowml run path/to/config.yaml

# Export standalone reproducible Python script for a model run
python -m mostlyshallowml export path/to/config.yaml --model ridge -o train_ridge.py

# List all runs and statuses in a project directory
python -m mostlyshallowml list-runs dev_data

# Delete a run (removes results, run metadata, predictions file, and saved model files)
python -m mostlyshallowml delete-run run_15553b5d --project-dir dev_data
```

---

## 5. Test Suite Execution

```bash
# Run full test suite including golden baseline verification (34 tests)
python -m pytest -v

# Run fast unit test suite (excludes slow golden fixture executions)
python -m pytest -v -m "not golden"
```

