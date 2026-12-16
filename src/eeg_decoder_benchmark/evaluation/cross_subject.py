"""LOSO evaluation with source-only and unlabeled-calibration contracts."""

from __future__ import annotations

import json

import pandas as pd

from ..models.csp_lda import build_csp_lda
from ..models.euclidean_alignment import align_subject_partitions
from ..models.tangent_logistic import build_tangent_logistic
from ..splits.cross_subject import loso_folds
from ..training.metrics import classification_metrics


def run_classical_loso(
    data, calibration_fraction: float | None = None, use_ea: bool = False, model_config=None
) -> pd.DataFrame:
    rows = []
    factories = {
        "csp_lda": (lambda: build_csp_lda(model_config.csp_components))
        if model_config
        else build_csp_lda,
        "tangent_logistic": (
            lambda: build_tangent_logistic(
                model_config.covariance_estimator, model_config.logistic_c
            )
        )
        if model_config
        else build_tangent_logistic,
    }
    for fold in loso_folds(data.metadata, calibration_fraction):
        X_train, X_test = data.X[fold.train], data.X[fold.test]
        if use_ea:
            if calibration_fraction is None:
                raise ValueError(
                    "EA on unseen target requires unlabeled calibration; "
                    "source-only EA is not comparable"
                )
            X_train, _, X_test = align_subject_partitions(
                data.X,
                data.metadata,
                fold.train,
                fold.calibration,
                fold.test,
                regularization=model_config.ea_regularization if model_config else 1e-6,
            )
        for name, factory in factories.items():
            estimator = factory()
            estimator.fit(X_train, data.y[fold.train])
            pred = estimator.predict(X_test)
            metrics = classification_metrics(data.y[fold.test], pred)
            rows.append(
                {
                    "subject": fold.subject,
                    "model": name,
                    "protocol": fold.protocol,
                    "alignment": "euclidean" if use_ea else "none",
                    "trial_ids": json.dumps(data.metadata.iloc[fold.test].trial_id.tolist()),
                    "y_true": json.dumps(data.y[fold.test].tolist()),
                    "y_pred": json.dumps(pred.tolist()),
                    "per_class_precision": json.dumps(metrics["per_class_precision"]),
                    "per_class_recall": json.dumps(metrics["per_class_recall"]),
                    "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
                    **{k: v for k, v in metrics.items() if not isinstance(v, list)},
                }
            )
    return pd.DataFrame(rows)
