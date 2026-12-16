"""Within-session cross-validation runner for classical decoders."""

from __future__ import annotations

import json

import pandas as pd

from ..models.csp_lda import build_csp_lda
from ..models.tangent_logistic import build_tangent_logistic
from ..splits.within_session import within_session_folds
from ..training.metrics import classification_metrics


def run_classical_within_session(
    data, config, models=("csp_lda", "tangent_logistic")
) -> pd.DataFrame:
    rows = []
    factories = {
        "csp_lda": lambda: build_csp_lda(config.models.csp_components),
        "tangent_logistic": lambda: build_tangent_logistic(
            config.models.covariance_estimator, config.models.logistic_c
        ),
    }
    for fold in within_session_folds(
        data.y, data.metadata, config.within_session.n_folds, config.within_session.seed
    ):
        for model_name in models:
            if model_name not in factories:
                raise ValueError(f"Unknown model: {model_name}")
            estimator = factories[model_name]()
            estimator.fit(data.X[fold.train], data.y[fold.train])
            prediction = estimator.predict(data.X[fold.test])
            metrics = classification_metrics(data.y[fold.test], prediction)
            rows.append(
                {
                    "subject": fold.subject,
                    "session": fold.session,
                    "fold": fold.fold,
                    "model": model_name,
                    "protocol": fold.protocol,
                    "trial_ids": json.dumps(data.metadata.iloc[fold.test].trial_id.tolist()),
                    "y_true": json.dumps(data.y[fold.test].tolist()),
                    "y_pred": json.dumps(prediction.tolist()),
                    "per_class_precision": json.dumps(metrics["per_class_precision"]),
                    "per_class_recall": json.dumps(metrics["per_class_recall"]),
                    "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
                    **{k: v for k, v in metrics.items() if not isinstance(v, list)},
                }
            )
    return pd.DataFrame(rows)
