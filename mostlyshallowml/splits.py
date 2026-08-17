"""Cross-validation and predefined splitting strategies.

The split method is always explicit and fully reproducible via seed.
Supported methods:
- 'random': Shuffles rows randomly into K folds.
- 'grouped': Partitions rows by group column so no group appears in both train and test partitions.
- 'predefined': Fixed train/test split supplied by a column in the data or a separate test file.
- Combination: Holding out specific groups entirely, then cross-validating across what remains.
"""

from typing import Iterator
import numpy as np
from sklearn.model_selection import GroupKFold, KFold


def is_train_val(v) -> bool:
    """Determine if a split column value indicates a training sample."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return v == 1
    s = str(v).strip().lower()
    return s in ["train", "training", "tr", "1", "true"]


def is_test_val(v) -> bool:
    """Determine if a split column value indicates a test sample."""
    if isinstance(v, (bool, np.bool_)):
        return not bool(v)
    if isinstance(v, (int, np.integer)):
        return v == 0
    s = str(v).strip().lower()
    return s in ["test", "testing", "te", "0", "false"]


def get_splits(
    split_config: dict,
    total_samples: int,
    seed: int,
    group_values: np.ndarray | None = None,
    split_col_values: np.ndarray | None = None,
    predefined_train_idx: np.ndarray | None = None,
    predefined_test_idx: np.ndarray | None = None,
) -> Iterator[tuple[int | str, np.ndarray, np.ndarray]]:
    """Generate train and test indices for each fold or evaluation set.

    Parameters
    ----------
    split_config : dict
        Dictionary containing split configuration.
    total_samples : int
        Number of rows in the dataset.
    seed : int
        Random seed for shuffling.
    group_values : np.ndarray, optional
        Array of group labels per sample.
    split_col_values : np.ndarray, optional
        Array of train/test indicator values from a split column.
    predefined_train_idx : np.ndarray, optional
        Predefined training indices (from separate test file).
    predefined_test_idx : np.ndarray, optional
        Predefined test indices (from separate test file).

    Yields
    ------
    fold_id : int or str
        1-based fold index (1..K) or "held-out test set".
    train_indices : np.ndarray
        Array of integer row indices for training.
    test_indices : np.ndarray
        Array of integer row indices for testing.
    """
    method = split_config["method"]

    # 1. Predefined splitting
    if method == "predefined":
        if predefined_train_idx is not None and predefined_test_idx is not None:
            yield "held-out test set", predefined_train_idx, predefined_test_idx
            return

        if split_col_values is not None:
            train_mask = np.zeros(len(split_col_values), dtype=bool)
            test_mask = np.zeros(len(split_col_values), dtype=bool)

            for idx, val in enumerate(split_col_values):
                if is_train_val(val):
                    train_mask[idx] = True
                elif is_test_val(val):
                    test_mask[idx] = True
                else:
                    raise ValueError(f"Unrecognized value in split column at row {idx}: '{val}'. Must be 'train'/'test' or 1/0.")

            train_idx = np.where(train_mask)[0]
            test_idx = np.where(test_mask)[0]

            if len(train_idx) == 0:
                raise ValueError("Predefined split column contains zero training rows.")
            if len(test_idx) == 0:
                raise ValueError("Predefined split column contains zero test rows.")

            yield "held-out test set", train_idx, test_idx
            return

        raise ValueError("Predefined splitting requested but no split column or test file was loaded.")

    # 2. Random or Grouped splitting
    n_folds = split_config.get("folds", 5)
    held_out_groups = split_config.get("held_out_groups")

    if group_values is not None:
        total_samples = len(group_values)

    # Handle held-out groups combination
    if held_out_groups is not None:
        if group_values is None:
            raise ValueError("Using 'held_out_groups' requires group values to be present.")

        is_held_out = np.isin(group_values, held_out_groups)
        held_out_idx = np.where(is_held_out)[0]
        if len(held_out_idx) == 0:
            raise ValueError(f"None of the specified held_out_groups {held_out_groups} were found in the dataset.")

        available_idx = np.where(~is_held_out)[0]
        if len(available_idx) == 0:
            raise ValueError("All rows were held out; no data remaining for training folds.")
    else:
        available_idx = np.arange(total_samples)
        held_out_idx = None

    if method == "random":
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold_idx, (rel_train, rel_test) in enumerate(kf.split(available_idx), start=1):
            train_idx = available_idx[rel_train]
            test_idx = available_idx[rel_test]
            yield fold_idx, train_idx, test_idx

        # If groups were held out, yield the evaluation on the held-out test set
        if held_out_idx is not None:
            yield "held-out test set", available_idx, held_out_idx

    elif method == "grouped":
        if group_values is None:
            raise ValueError("Grouped splitting requires 'split.group_column' and group values to be present.")

        rem_groups = group_values[available_idx]
        unique_groups = np.unique(rem_groups)
        group_col_name = split_config.get("group_column", "group")

        if len(unique_groups) < n_folds:
            raise ValueError(
                f"Cannot create {n_folds} folds with only {len(unique_groups)} unique groups in column '{group_col_name}'. "
                f"Folds must be <= number of unique groups."
            )

        gkf = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold_idx, (rel_train, rel_test) in enumerate(gkf.split(available_idx, groups=rem_groups), start=1):
            train_idx = available_idx[rel_train]
            test_idx = available_idx[rel_test]
            yield fold_idx, train_idx, test_idx

        # If groups were held out, yield the evaluation on the held-out test set
        if held_out_idx is not None:
            yield "held-out test set", available_idx, held_out_idx

    else:
        raise ValueError(f"Unsupported split method: '{method}'. Allowed: ['random', 'grouped', 'predefined']")
