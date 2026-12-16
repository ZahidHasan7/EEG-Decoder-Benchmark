"""Leakage guards. Subject disjointness applies to the cross-subject protocol only."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


class LeakageError(AssertionError):
    """Raised explicitly so the guards also run under ``python -O``."""


@dataclass(frozen=True)
class Fold:
    protocol: str  # within_session | loso_source_only | loso_unlabeled_calibration
    subject: int  # evaluated subject
    test: np.ndarray
    train: np.ndarray
    calibration: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    session: str | None = None
    fold: int = 0


def assert_trial_disjoint(fold: Fold, metadata: pd.DataFrame) -> None:
    ids = metadata.trial_id.to_numpy()
    parts = {"train": fold.train, "calibration": fold.calibration, "test": fold.test}
    seen: set[str] = set()
    for name, index in parts.items():
        current = set(ids[index])
        if len(current) != len(index):
            raise LeakageError(f"Repeated trial inside {name}")
        if seen & current:
            raise LeakageError(f"Trials shared with {name}: {sorted(seen & current)[:3]}")
        seen |= current
    if len(fold.train) == 0 or len(fold.test) == 0:
        raise LeakageError("Empty train or test partition")


def assert_subject_disjoint(fold: Fold, metadata: pd.DataFrame) -> None:
    subjects = metadata.subject.to_numpy()
    train = set(subjects[fold.train].tolist())
    target = set(subjects[fold.test].tolist()) | set(subjects[fold.calibration].tolist())
    if train & target:
        raise LeakageError(f"Subjects in both source and target: {sorted(train & target)}")
    if target != {fold.subject}:
        raise LeakageError(f"Target partitions must hold only subject {fold.subject}")
