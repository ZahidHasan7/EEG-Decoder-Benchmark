"""Five-seed EEGNet evaluation with validation isolated from the final test fold."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit

from ..models.eegnet import build_eegnet
from ..models.euclidean_alignment import align_eegnet_partitions
from ..splits.cross_subject import loso_folds
from ..splits.within_session import within_session_folds
from ..training.device import compare_cpu_mps
from ..training.metrics import classification_metrics
from ..training.trainer import TrainingConfig, predict_eegnet, train_eegnet


def torch_batch(X):
    """Create a float32 batch with the current Braindecode 3-D input convention."""
    return torch.as_tensor(X, dtype=torch.float32)


def source_subject_validation_split(
    data, source_indices: np.ndarray, seed: int, validation_fraction: float = 0.2
):
    """Hold out stratified validation trials within every source participant."""
    fit_parts = []
    validation_parts = []
    subjects = data.metadata.iloc[source_indices].subject.to_numpy()
    for subject in np.unique(subjects):
        local = np.flatnonzero(subjects == subject)
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=validation_fraction, random_state=seed + int(subject)
        )
        fit_local, val_local = next(splitter.split(local, data.y[source_indices[local]]))
        fit_parts.append(source_indices[local[fit_local]])
        validation_parts.append(source_indices[local[val_local]])
    return np.concatenate(fit_parts), np.concatenate(validation_parts)


def _fit_one(
    data,
    train_idx,
    test_idx,
    seed,
    settings,
    protocol,
    subject,
    session=None,
    fold=None,
    prepared_partitions=None,
):
    y_train = data.y[train_idx]
    if prepared_partitions is None:
        if protocol == "within_session":
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
            fit_local, val_local = next(splitter.split(train_idx, y_train))
        else:
            fit_idx, val_idx = source_subject_validation_split(data, train_idx, seed)
            fit_X, val_X, test_X = data.X[fit_idx], data.X[val_idx], data.X[test_idx]
        if protocol == "within_session":
            fit_idx, val_idx = train_idx[fit_local], train_idx[val_local]
        fit_X, val_X, test_X = data.X[fit_idx], data.X[val_idx], data.X[test_idx]
    else:
        fit_idx, val_idx = prepared_partitions[0], prepared_partitions[1]
        fit_X, val_X, test_X = prepared_partitions[2:]
    model = build_eegnet(data.X.shape[1], len(np.unique(data.y)), data.X.shape[2])
    cfg = TrainingConfig(
        epochs=settings["epochs"],
        batch_size=settings["batch_size"],
        learning_rate=settings["learning_rate"],
        weight_decay=settings.get("weight_decay", 1e-4),
        patience=settings["patience"],
        seed=seed,
        prefer_mps=True,
    )
    fold_label = fold if fold is not None else "na"
    log_name = (
        f"{settings.get('run_id', 'untracked')}_{protocol}_S{subject:02d}_"
        f"{session or 'all'}_fold{fold_label}_seed{seed}"
        f"{'_ea' if prepared_partitions is not None else ''}.csv"
    )
    log_path = Path("results/logs") / log_name
    trained = train_eegnet(model, fit_X, data.y[fit_idx], val_X, data.y[val_idx], cfg, log_path)
    device_check = compare_cpu_mps(trained["model"], torch_batch(test_X[: min(16, len(test_idx))]))
    pred = predict_eegnet(trained["model"], test_X)
    metrics = classification_metrics(data.y[test_idx], pred)
    return {
        "subject": subject,
        "session": session,
        "fold": fold,
        "seed": seed,
        "model": "eegnet",
        "protocol": protocol,
        "training_seconds": trained["training_seconds"],
        "epochs_trained": trained["epochs_trained"],
        "parameter_count": trained["parameter_count"],
        "cpu_mps_max_abs_difference": device_check.get("max_abs_difference"),
        "cpu_mps_mean_abs_difference": device_check.get("mean_abs_difference"),
        "cpu_mps_relative_mean_difference": device_check.get("relative_mean_difference"),
        "cpu_mps_prediction_agreement": device_check.get("prediction_agreement"),
        "trial_ids": json.dumps(data.metadata.iloc[test_idx].trial_id.tolist()),
        "y_true": json.dumps(data.y[test_idx].tolist()),
        "y_pred": json.dumps(pred.tolist()),
        "per_class_precision": json.dumps(metrics["per_class_precision"]),
        "per_class_recall": json.dumps(metrics["per_class_recall"]),
        "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
        **{k: v for k, v in metrics.items() if not isinstance(v, list)},
    }


def run_eegnet_within_session(data, n_folds: int, split_seed: int, seeds, settings) -> pd.DataFrame:
    rows = []
    for fold in within_session_folds(data.y, data.metadata, n_folds, split_seed):
        for seed in seeds:
            rows.append(
                _fit_one(
                    data,
                    fold.train,
                    fold.test,
                    seed,
                    settings,
                    "within_session",
                    fold.subject,
                    fold.session,
                    fold.fold,
                )
            )
    return pd.DataFrame(rows)


def run_eegnet_loso(
    data, calibration_fraction: float | None, seeds, settings, use_ea: bool = False
) -> pd.DataFrame:
    rows = []
    if use_ea and calibration_fraction is None:
        raise ValueError(
            "EA on an unseen target requires the declared unlabeled-calibration contract"
        )
    for fold in loso_folds(data.metadata, calibration_fraction):
        for seed in seeds:
            if use_ea:
                fit_idx, val_idx = source_subject_validation_split(data, fold.train, seed)
                fit_X, val_X, test_X = align_eegnet_partitions(
                    data.X,
                    data.metadata,
                    fit_idx,
                    val_idx,
                    fold.calibration,
                    fold.test,
                    regularization=settings.get("ea_regularization", 1e-6),
                )
                prepared = (fit_idx, val_idx, fit_X, val_X, test_X)
                rows.append(
                    _fit_one(
                        data,
                        fold.train,
                        fold.test,
                        seed,
                        settings,
                        fold.protocol,
                        fold.subject,
                        prepared_partitions=prepared,
                    )
                )
            else:
                rows.append(
                    _fit_one(
                        data, fold.train, fold.test, seed, settings, fold.protocol, fold.subject
                    )
                )
    result = pd.DataFrame(rows)
    # Same column as the classical LOSO runner, so statistics never pool EA and non-EA rows.
    result["alignment"] = "euclidean" if use_ea else "none"
    return result
