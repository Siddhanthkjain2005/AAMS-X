"""Partition e-CALLISTO observations into disjoint UTC-day groups."""

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .records import CLASSES, Record


def split_days(records: list[Record], seed: int = 42) -> dict[str, np.ndarray]:
    labels = np.array([record.label for record in records])
    days = np.array([record.utc_date for record in records])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = [test for _, test in splitter.split(labels, labels, days)]
    partitions = {"train": np.sort(np.concatenate(folds[2:])), "validation": folds[1], "test": folds[0]}
    for name, indices in partitions.items():
        if set(labels[indices]) != set(range(len(CLASSES))):
            raise ValueError(f"All classes must be represented in {name}; inspect the date groups")
    return partitions
