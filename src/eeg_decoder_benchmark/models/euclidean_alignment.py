"""Subject-wise Euclidean Alignment (EA) using permitted unlabeled data only."""

from __future__ import annotations

import numpy as np


def _matrix_inverse_sqrt(matrix: np.ndarray, regularization: float) -> np.ndarray:
    matrix = (matrix + matrix.T) / 2
    values, vectors = np.linalg.eigh(matrix)
    values = np.maximum(values, regularization)
    return (vectors * (1.0 / np.sqrt(values))) @ vectors.T


class EuclideanAligner:
    """Whiten each subject using mean trial covariance from that subject's allowed data."""

    def __init__(self, regularization: float = 1e-6):
        if regularization <= 0:
            raise ValueError("regularization must be positive")
        self.regularization = regularization
        self.reference_: np.ndarray | None = None
        self.transform_: np.ndarray | None = None

    def fit(self, X_unlabeled: np.ndarray) -> EuclideanAligner:
        X = np.asarray(X_unlabeled, dtype=np.float64)
        if X.ndim != 3 or X.shape[0] < 2:
            raise ValueError("Expected at least two trials with shape (trials, channels, samples)")
        if not np.isfinite(X).all():
            raise ValueError("Calibration data contains non-finite values")
        covariances = np.einsum("nct,ndt->ncd", X, X) / X.shape[-1]
        self.reference_ = covariances.mean(axis=0)
        self.transform_ = _matrix_inverse_sqrt(self.reference_, self.regularization)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.transform_ is None:
            raise RuntimeError("Call fit before transform")
        X = np.asarray(X)
        if X.ndim != 3 or X.shape[1] != self.transform_.shape[0]:
            raise ValueError("Input channel dimension does not match fitted alignment")
        return np.einsum("cd,ndt->nct", self.transform_, X).astype(np.float32)

    def fit_transform(self, X_unlabeled: np.ndarray) -> np.ndarray:
        return self.fit(X_unlabeled).transform(X_unlabeled)


def align_subject_partitions(
    X: np.ndarray,
    metadata,
    train_indices: np.ndarray,
    calibration_indices: np.ndarray,
    evaluation_indices: np.ndarray,
    regularization: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align source subjects from their training trials and target from unlabeled calibration.

    Labels are intentionally absent from this API. Calibration indices cannot be scored.
    """
    train_indices = np.asarray(train_indices, dtype=int)
    calibration_indices = np.asarray(calibration_indices, dtype=int)
    evaluation_indices = np.asarray(evaluation_indices, dtype=int)
    if np.intersect1d(calibration_indices, evaluation_indices).size:
        raise ValueError("Calibration trials cannot also be scored")
    if np.intersect1d(train_indices, evaluation_indices).size:
        raise ValueError("Training and evaluation trials overlap")
    train_out = np.empty_like(X[train_indices], dtype=np.float32)
    test_out = np.empty_like(X[evaluation_indices], dtype=np.float32)
    calibration_out = np.empty_like(X[calibration_indices], dtype=np.float32)
    train_subjects = metadata.iloc[train_indices].subject.to_numpy()
    for subject in np.unique(train_subjects):
        local = np.flatnonzero(train_subjects == subject)
        aligner = EuclideanAligner(regularization).fit(X[train_indices[local]])
        train_out[local] = aligner.transform(X[train_indices[local]])
    if len(calibration_indices):
        # Estimate a separate target transform per session: each session has its own
        # calibration budget and its own distribution shift.
        calibration_subjects = metadata.iloc[calibration_indices].subject.to_numpy()
        if len(np.unique(calibration_subjects)) != 1:
            raise ValueError("Calibration indices must belong to exactly one target subject")
        evaluation_subjects = metadata.iloc[evaluation_indices].subject.to_numpy()
        if set(evaluation_subjects) != set(calibration_subjects):
            raise ValueError("Calibration and evaluation must belong to the same target subject")
        calibration_sessions = metadata.iloc[calibration_indices].session.to_numpy()
        evaluation_sessions = metadata.iloc[evaluation_indices].session.to_numpy()
        if set(evaluation_sessions) != set(calibration_sessions):
            raise ValueError("Every target evaluation session must have calibration trials")
        for session in np.unique(calibration_sessions):
            cal_local = np.flatnonzero(calibration_sessions == session)
            eval_local = np.flatnonzero(evaluation_sessions == session)
            if len(cal_local) == 0 or len(eval_local) == 0:
                continue
            target_aligner = EuclideanAligner(regularization).fit(X[calibration_indices[cal_local]])
            calibration_out[cal_local] = target_aligner.transform(X[calibration_indices[cal_local]])
            test_out[eval_local] = target_aligner.transform(X[evaluation_indices[eval_local]])
    else:
        # Source-only contract: target data must not be used to fit an aligner.
        # Return raw target data; source-only alignment is not defined for an unseen target.
        test_out = X[evaluation_indices].astype(np.float32)
    return train_out, calibration_out, test_out


def align_eegnet_partitions(
    X: np.ndarray,
    metadata,
    source_fit_indices: np.ndarray,
    source_validation_indices: np.ndarray,
    target_calibration_indices: np.ndarray,
    target_evaluation_indices: np.ndarray,
    regularization: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """EA variant that fits source transforms on model-fit trials, not validation trials."""
    fit_idx = np.asarray(source_fit_indices, dtype=int)
    val_idx = np.asarray(source_validation_indices, dtype=int)
    cal_idx = np.asarray(target_calibration_indices, dtype=int)
    eval_idx = np.asarray(target_evaluation_indices, dtype=int)
    if any(
        np.intersect1d(a, b).size
        for a, b in (
            (fit_idx, val_idx),
            (fit_idx, eval_idx),
            (val_idx, eval_idx),
            (cal_idx, eval_idx),
        )
    ):
        raise ValueError("Fit, validation, calibration and evaluation partitions must be disjoint")
    fit_out = np.empty_like(X[fit_idx], dtype=np.float32)
    val_out = np.empty_like(X[val_idx], dtype=np.float32)
    eval_out = np.empty_like(X[eval_idx], dtype=np.float32)
    fit_subjects = metadata.iloc[fit_idx].subject.to_numpy()
    val_subjects = metadata.iloc[val_idx].subject.to_numpy()
    if set(val_subjects) - set(fit_subjects):
        raise ValueError("Every source validation subject must have source fit trials")
    for subject in np.unique(fit_subjects):
        fit_local = np.flatnonzero(fit_subjects == subject)
        val_local = np.flatnonzero(val_subjects == subject)
        aligner = EuclideanAligner(regularization).fit(X[fit_idx[fit_local]])
        fit_out[fit_local] = aligner.transform(X[fit_idx[fit_local]])
        if len(val_local):
            val_out[val_local] = aligner.transform(X[val_idx[val_local]])
    calibration_subjects = metadata.iloc[cal_idx].subject.to_numpy()
    evaluation_subjects = metadata.iloc[eval_idx].subject.to_numpy()
    if len(np.unique(calibration_subjects)) != 1 or set(evaluation_subjects) != set(
        calibration_subjects
    ):
        raise ValueError("Calibration and evaluation must belong to the same held-out subject")
    cal_sessions = metadata.iloc[cal_idx].session.to_numpy()
    eval_sessions = metadata.iloc[eval_idx].session.to_numpy()
    if set(eval_sessions) != set(cal_sessions):
        raise ValueError("Every target evaluation session must have calibration trials")
    for session in np.unique(cal_sessions):
        cal_local = np.flatnonzero(cal_sessions == session)
        eval_local = np.flatnonzero(eval_sessions == session)
        if not len(eval_local):
            continue
        aligner = EuclideanAligner(regularization).fit(X[cal_idx[cal_local]])
        eval_out[eval_local] = aligner.transform(X[eval_idx[eval_local]])
    return fit_out, val_out, eval_out
