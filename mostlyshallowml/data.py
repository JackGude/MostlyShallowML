"""Dataset loading, validation, and SHA-256 fingerprinting for MostlyShallowML.

Supports CSV and Excel datasets, glob pattern column expansion, fast SHA-256
content hashing, and pre-run validation against missing values (NaNs).
"""

from dataclasses import dataclass
import fnmatch
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd


def compute_file_fingerprint(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of file contents on disk.

    Parameters
    ----------
    file_path : str or Path
        Path to the file to hash.

    Returns
    -------
    str
        Full 64-character SHA-256 hex digest string.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found for fingerprint calculation: {path}")

    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _read_dataframe(file_path: str | Path) -> pd.DataFrame:
    """Read a CSV or Excel file into a pandas DataFrame."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix in [".csv", ".txt"]:
        return pd.read_csv(path)
    elif suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported file format '{suffix}'. Supported formats: .csv, .xlsx, .xls")


@dataclass
class LoadedDataset:
    """Container holding loaded features, targets, group values, and metadata."""

    X: pd.DataFrame
    y: pd.DataFrame
    sample_ids: np.ndarray
    fingerprint: str
    filename: str = ""
    test_filename: str | None = None
    group_values: np.ndarray | None = None
    split_col_values: np.ndarray | None = None
    predefined_train_idx: np.ndarray | None = None
    predefined_test_idx: np.ndarray | None = None
    test_fingerprint: str | None = None
    input_cols: list[str] | None = None
    output_cols: list[str] | None = None

    @property
    def total_rows(self) -> int:
        return len(self.X)

    @property
    def total_cols(self) -> int:
        return len(self.X.columns)


def resolve_input_columns(df_columns: list[str] | pd.Index, input_specs: list[str], filename: str) -> list[str]:
    """Expand explicit column names and glob patterns against dataframe columns."""
    resolved = []
    cols_list = list(df_columns)

    for spec in input_specs:
        if any(char in spec for char in ["*", "?", "["]):
            matched = fnmatch.filter(cols_list, spec)
            if not matched:
                raise ValueError(f"Input pattern '{spec}' matched 0 columns in dataset '{filename}'.")
            for col in matched:
                if col not in resolved:
                    resolved.append(col)
        else:
            if spec not in cols_list:
                raise ValueError(f"Input column '{spec}' not found in dataset '{filename}'.")
            if spec not in resolved:
                resolved.append(spec)

    return resolved


def load_dataset(
    file_path: str | Path,
    input_cols: list[str],
    output_cols: list[str],
    group_col: str | None = None,
    split_col: str | None = None,
    test_file_path: str | Path | None = None,
) -> LoadedDataset:
    """Load primary (and optional test) dataset and prepare input/output matrices.

    Parameters
    ----------
    file_path : str or Path
        Path to the primary CSV or Excel file.
    input_cols : list[str]
        List of column names or glob patterns (e.g. 'wavelength_*') to use as predictors.
    output_cols : list[str]
        List of column names to predict.
    group_col : str, optional
        Name of grouping column, if applicable.
    split_col : str, optional
        Name of column marking train vs test for predefined split.
    test_file_path : str or Path, optional
        Path to secondary file containing predefined test set.

    Returns
    -------
    LoadedDataset
        Container with matrices and metadata.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    fingerprint = compute_file_fingerprint(path)
    df = _read_dataframe(path)

    # 1. Expand input columns (glob patterns)
    resolved_inputs = resolve_input_columns(df.columns, input_cols, path.name)

    # 2. Validate output columns
    missing_outputs = [c for c in output_cols if c not in df.columns]
    if missing_outputs:
        raise ValueError(f"Output column(s) not found in dataset '{path.name}': {missing_outputs}")

    if group_col and group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' not found in dataset '{path.name}'.")

    if split_col and split_col not in df.columns:
        raise ValueError(f"Predefined split column '{split_col}' not found in dataset '{path.name}'.")

    # 3. Missing values (NaN) pre-validation
    nan_counts = {}
    for col in resolved_inputs + output_cols:
        cnt = int(df[col].isna().sum())
        if cnt > 0:
            nan_counts[col] = cnt

    if group_col and group_col in df.columns:
        cnt = int(df[group_col].isna().sum())
        if cnt > 0:
            nan_counts[group_col] = cnt

    if nan_counts:
        details = ", ".join(f"'{col}': {cnt} missing row(s)" for col, cnt in nan_counts.items())
        raise ValueError(
            f"Dataset '{path.name}' contains missing values (NaN) in selected columns: {details}. "
            f"Please impute or handle missing values prior to loading."
        )

    split_col_values = df[split_col].to_numpy() if split_col else None

    # Handle optional separate test file
    if test_file_path is not None:
        t_path = Path(test_file_path)
        if not t_path.exists():
            raise FileNotFoundError(f"Test dataset file not found: {t_path}")
        test_fingerprint = compute_file_fingerprint(t_path)
        test_df = _read_dataframe(t_path)

        # Check column presence in test data
        missing_test_inputs = [c for c in resolved_inputs if c not in test_df.columns]
        if missing_test_inputs:
            raise ValueError(f"Input column(s) not found in test dataset '{t_path.name}': {missing_test_inputs}")

        missing_test_outputs = [c for c in output_cols if c not in test_df.columns]
        if missing_test_outputs:
            raise ValueError(f"Output column(s) not found in test dataset '{t_path.name}': {missing_test_outputs}")

        # Check test NaNs
        test_nan_counts = {}
        for col in resolved_inputs + output_cols:
            cnt = int(test_df[col].isna().sum())
            if cnt > 0:
                test_nan_counts[col] = cnt

        if test_nan_counts:
            details = ", ".join(f"'{col}': {cnt} missing row(s)" for col, cnt in test_nan_counts.items())
            raise ValueError(
                f"Test dataset '{t_path.name}' contains missing values (NaN) in selected columns: {details}. "
                f"Please impute or handle missing values prior to loading."
            )

        n_train = len(df)
        n_test = len(test_df)

        predefined_train_idx = np.arange(0, n_train)
        predefined_test_idx = np.arange(n_train, n_train + n_test)

        X = pd.concat([df[resolved_inputs], test_df[resolved_inputs]], ignore_index=True)
        y = pd.concat([df[output_cols], test_df[output_cols]], ignore_index=True)

        sample_ids = np.concatenate([df.index.to_numpy(), test_df.index.to_numpy()])

        if group_col:
            train_groups = df[group_col].to_numpy() if group_col in df.columns else np.array([""] * n_train)
            test_groups = test_df[group_col].to_numpy() if group_col in test_df.columns else np.array([""] * n_test)
            group_values = np.concatenate([train_groups, test_groups])
        else:
            group_values = None

        return LoadedDataset(
            X=X,
            y=y,
            sample_ids=sample_ids,
            fingerprint=fingerprint,
            filename=path.name,
            test_filename=t_path.name,
            group_values=group_values,
            split_col_values=None,
            predefined_train_idx=predefined_train_idx,
            predefined_test_idx=predefined_test_idx,
            test_fingerprint=test_fingerprint,
            input_cols=resolved_inputs,
            output_cols=output_cols,
        )

    # Single primary dataset
    X = df[resolved_inputs].copy()
    y = df[output_cols].copy()
    sample_ids = df.index.to_numpy()
    group_values = df[group_col].to_numpy() if group_col else None

    return LoadedDataset(
        X=X,
        y=y,
        sample_ids=sample_ids,
        fingerprint=fingerprint,
        filename=path.name,
        group_values=group_values,
        split_col_values=split_col_values,
        input_cols=resolved_inputs,
        output_cols=output_cols,
    )
