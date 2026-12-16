import dataclasses

import numpy as np
import pytest
from moabb.evaluations.splitters import CrossSubjectSplitter
from sklearn.model_selection import LeaveOneGroupOut

from eeg_decoder_benchmark.splits.cross_subject import loso_folds
from eeg_decoder_benchmark.splits.validation import (
    LeakageError,
    assert_subject_disjoint,
    assert_trial_disjoint,
)


@pytest.mark.parametrize("fraction", [None, 0.2])
def test_each_subject_held_out_once(data, fraction):
    folds = list(loso_folds(data.metadata, fraction))
    assert [f.subject for f in folds] == list(range(1, 10))
    for f in folds:
        assert set(data.metadata.subject.iloc[f.train]) == set(range(1, 10)) - {f.subject}
        assert len(f.train) == 8 * 576
    scored = np.concatenate([f.test for f in folds])
    assert len(scored) == len(np.unique(scored)) == (5184 if fraction is None else 9 * 2 * 231)


def test_calibration_is_first_57_trials_of_each_session(data):
    fold = next(loso_folds(data.metadata, 0.2))
    assert fold.calibration.tolist() == [*range(57), *range(288, 345)]


def test_guard_rejects_subject_leak(data):
    fold = next(loso_folds(data.metadata))
    # Move one target trial into training: trials stay disjoint, subjects do not.
    bad = dataclasses.replace(fold, train=np.append(fold.train, fold.test[0]), test=fold.test[1:])
    assert_trial_disjoint(bad, data.metadata)
    with pytest.raises(LeakageError, match="both source and target"):
        assert_subject_disjoint(bad, data.metadata)


def test_guard_rejects_scored_calibration_trial(data):
    fold = next(loso_folds(data.metadata, 0.2))
    bad = dataclasses.replace(fold, test=np.append(fold.test, fold.calibration[0]))
    with pytest.raises(LeakageError, match="shared"):
        assert_trial_disjoint(bad, data.metadata)


@pytest.mark.parametrize("fraction", [0.0, 0.2])
def test_matches_moabb_splitter(data, fraction):
    reference = CrossSubjectSplitter(cv_class=LeaveOneGroupOut, calibration_size=fraction)
    ours = loso_folds(data.metadata, fraction or None)
    for mine, theirs in zip(ours, reference.split(data.y, data.metadata), strict=True):
        train, *calibration, test = theirs
        assert np.array_equal(mine.train, train)
        assert np.array_equal(mine.test, test)
        if fraction:
            assert np.array_equal(mine.calibration, calibration[0])
