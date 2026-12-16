"""Leave-one-subject-out under two information-access contracts."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from .validation import Fold, assert_subject_disjoint, assert_trial_disjoint


def loso_folds(metadata: pd.DataFrame, calibration_fraction: float | None = None) -> Iterator[Fold]:
    """Yield one fold per subject. Takes no labels, so selection cannot depend on them.

    ``None`` gives source-only LOSO. A fraction reserves the first trials of each
    target session as unlabeled calibration, which is never scored.
    """
    subjects, sessions = metadata.subject.to_numpy(), metadata.session.to_numpy()
    unique = np.unique(subjects)
    if len(unique) < 2:
        raise ValueError("LOSO needs at least two subjects")
    for subject in unique:
        target = np.flatnonzero(subjects == subject)
        calibration = np.array([], dtype=int)
        protocol = "loso_source_only"
        if calibration_fraction is not None:
            protocol = "loso_unlabeled_calibration"
            chosen = []
            for session in np.unique(sessions[target]):
                index = target[sessions[target] == session]
                n = min(max(int(np.floor(calibration_fraction * len(index))), 1), len(index) - 1)
                chosen.append(index[:n])
            calibration = np.concatenate(chosen)
        fold = Fold(
            protocol,
            int(subject),
            test=np.setdiff1d(target, calibration),
            train=np.flatnonzero(subjects != subject),
            calibration=calibration,
        )
        assert_trial_disjoint(fold, metadata)
        assert_subject_disjoint(fold, metadata)
        yield fold
