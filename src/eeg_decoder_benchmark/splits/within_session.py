"""Stratified k-fold inside each (subject, session); same folds as MOABB."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .validation import Fold, assert_trial_disjoint


def within_session_folds(
    y: np.ndarray, metadata: pd.DataFrame, n_folds: int, seed: int
) -> Iterator[Fold]:
    subjects, sessions = metadata.subject.to_numpy(), metadata.session.to_numpy()
    for subject in np.unique(subjects):
        for session in np.unique(sessions[subjects == subject]):
            index = np.flatnonzero((subjects == subject) & (sessions == session))
            splitter = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
            for k, (train, test) in enumerate(splitter.split(index, y[index])):
                fold = Fold(
                    "within_session",
                    int(subject),
                    index[test],
                    index[train],
                    session=str(session),
                    fold=k,
                )
                assert_trial_disjoint(fold, metadata)
                yield fold
