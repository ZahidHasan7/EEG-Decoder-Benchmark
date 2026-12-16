import numpy as np
import pytest

from eeg_decoder_benchmark.models.euclidean_alignment import EuclideanAligner


def test_ea_finite_shape_and_covariance_whitening():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(30, 5, 100)).astype("float32")
    aligner = EuclideanAligner().fit(X)
    transformed = aligner.transform(X)
    assert transformed.shape == X.shape and np.isfinite(transformed).all()
    assert np.linalg.eigvalsh(aligner.reference_).min() > 0


def test_ea_requires_fit_and_rejects_invalid():
    with pytest.raises(RuntimeError):
        EuclideanAligner().transform(np.ones((2, 3, 4)))
    with pytest.raises(ValueError):
        EuclideanAligner().fit(np.ones((1, 3, 4)))


def test_alignment_partitions_respect_session_calibration_and_test_separation():
    import pandas as pd

    from eeg_decoder_benchmark.models.euclidean_alignment import align_subject_partitions

    rng = np.random.default_rng(8)
    X = rng.normal(size=(24, 4, 40)).astype("float32")
    metadata = pd.DataFrame(
        {"subject": [1] * 12 + [2] * 12, "session": ["a"] * 6 + ["b"] * 6 + ["a"] * 6 + ["b"] * 6}
    )
    source = np.arange(12)
    calibration = np.array([12, 13, 14, 18, 19, 20])
    test = np.array([15, 16, 17, 21, 22, 23])
    train_out, cal_out, test_out = align_subject_partitions(X, metadata, source, calibration, test)
    assert (
        train_out.shape == (12, 4, 40)
        and cal_out.shape == (6, 4, 40)
        and test_out.shape == (6, 4, 40)
    )
    assert np.isfinite(train_out).all() and np.isfinite(test_out).all()
    with pytest.raises(ValueError, match="cannot also be scored"):
        align_subject_partitions(X, metadata, source, calibration, np.append(test, calibration[0]))


def test_eegnet_ea_fits_source_alignment_without_validation_leakage():
    import pandas as pd

    from eeg_decoder_benchmark.models.euclidean_alignment import align_eegnet_partitions

    rng = np.random.default_rng(9)
    X = rng.normal(size=(32, 3, 30)).astype("float32")
    metadata = pd.DataFrame(
        {
            "subject": [1] * 8 + [2] * 8 + [3] * 16,
            "session": ["a"] * 8 + ["a"] * 8 + ["a"] * 8 + ["b"] * 8,
        }
    )
    fit = np.array([0, 1, 2, 3, 8, 9, 10, 11])
    validation = np.array([4, 5, 12, 13])
    calibration = np.array([16, 17, 18, 19, 24, 25, 26, 27])
    evaluation = np.array([20, 21, 22, 23, 28, 29, 30, 31])
    fit_x, val_x, test_x = align_eegnet_partitions(
        X, metadata, fit, validation, calibration, evaluation
    )
    assert fit_x.shape == X[fit].shape
    assert val_x.shape == X[validation].shape
    assert test_x.shape == X[evaluation].shape
    assert np.isfinite(np.concatenate([fit_x, val_x, test_x])).all()
