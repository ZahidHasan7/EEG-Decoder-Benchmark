import numpy as np
from moabb.evaluations.splitters import WithinSessionSplitter

from eeg_decoder_benchmark.splits.within_session import within_session_folds


def test_folds_are_stratified_trial_disjoint_and_complete(data):
    folds = list(within_session_folds(data.y, data.metadata, 5, 42))
    assert len(folds) == 9 * 2 * 5
    for f in folds:
        assert not set(f.train) & set(f.test)
        # Subject overlap is expected here; only one subject-session is involved.
        both = data.metadata.iloc[np.concatenate([f.train, f.test])]
        assert both.subject.nunique() == both.session.nunique() == 1
        assert np.ptp(np.bincount(data.y[f.test], minlength=4)) <= 1
    scored = np.sort(np.concatenate([f.test for f in folds]))
    assert np.array_equal(scored, np.arange(len(data.y)))


def test_seed_reproducibility(data):
    def run(seed):
        return [tuple(f.test) for f in within_session_folds(data.y, data.metadata, 5, seed)]

    assert run(42) == run(42)
    assert run(42) != run(43)


def test_matches_moabb_splitter(data):
    reference = WithinSessionSplitter(n_folds=5, random_state=42)
    theirs = {frozenset(test.tolist()) for _, test in reference.split(data.y, data.metadata)}
    ours = {frozenset(f.test.tolist()) for f in within_session_folds(data.y, data.metadata, 5, 42)}
    assert ours == theirs
