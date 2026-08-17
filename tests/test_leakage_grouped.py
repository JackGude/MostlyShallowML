"""Step 3 / Checkpoint 4 Behavioral Test: Verify zero group leakage in grouped splitting.

Asserts that when grouped splitting is run on data with a known group column,
no group identifier appears in both the training and test portions of any fold.
"""

import numpy as np
from mostlyshallowml.splits import get_splits


def test_zero_group_leakage_across_folds():
    """Verify that grouped splitting never places samples from the same group in both train and test sets."""
    # Construct group membership by hand: 6 unique specimens, 3 scans per specimen
    unique_specimens = ["SPEC_A", "SPEC_B", "SPEC_C", "SPEC_D", "SPEC_E", "SPEC_F"]
    group_values = np.repeat(unique_specimens, 3)
    total_samples = len(group_values)

    split_config = {
        "method": "grouped",
        "group_column": "specimen_id",
        "folds": 3,
    }
    seed = 42

    splits = list(get_splits(
        split_config=split_config,
        total_samples=total_samples,
        seed=seed,
        group_values=group_values,
    ))

    assert len(splits) == 3, f"Expected 3 folds, got {len(splits)}"

    all_groups_set = set(unique_specimens)

    for fold_id, train_idx, test_idx in splits:
        train_groups = set(group_values[train_idx])
        test_groups = set(group_values[test_idx])

        # 1. Zero group leakage: train and test groups must be strictly disjoint
        leakage = train_groups.intersection(test_groups)
        assert len(leakage) == 0, (
            f"Fold {fold_id} has group leakage! Groups in both train and test: {leakage}"
        )

        # 2. Together they must cover all groups
        assert train_groups.union(test_groups) == all_groups_set, (
            f"Fold {fold_id} missed some groups: {all_groups_set - (train_groups | test_groups)}"
        )
