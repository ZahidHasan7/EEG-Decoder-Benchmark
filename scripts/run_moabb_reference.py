"""Compute a like-for-like MOABB reference for the within-session classical results.

MOABB's own ``WithinSessionEvaluation`` is run on the same dataset, paradigm settings
and pipeline objects as ``run_within_session.py``. Any difference between the two
tables then comes from the evaluation code (splits, epoching, label mapping), not from
different pipelines or preprocessing, which is exactly what the week-14 check needs.

Output: one row per (model, subject) with the mean accuracy over sessions, in the
schema expected by ``compare_benchmark.py``.

    uv run python scripts/run_moabb_reference.py
    uv run python scripts/compare_benchmark.py \\
        --observed results/tables/within_session_classical_subject_summary.csv \\
        --reference results/tables/moabb_reference_within_session.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from moabb.datasets import BNCI2014_001
from moabb.evaluations import WithinSessionEvaluation

from eeg_decoder_benchmark.config import load_config
from eeg_decoder_benchmark.data.preprocessing import build_paradigm
from eeg_decoder_benchmark.models.csp_lda import build_csp_lda
from eeg_decoder_benchmark.models.tangent_logistic import build_tangent_logistic


def moabb_reference(config, dataset=None) -> pd.DataFrame:
    """Return subject-level MOABB within-session accuracy for the repository pipelines."""
    dataset = dataset or BNCI2014_001()
    dataset.subject_list = list(config.dataset.subjects)
    pipelines = {
        "csp_lda": build_csp_lda(config.models.csp_components),
        "tangent_logistic": build_tangent_logistic(
            config.models.covariance_estimator, config.models.logistic_c
        ),
    }
    evaluation = WithinSessionEvaluation(
        paradigm=build_paradigm(config),
        datasets=[dataset],
        random_state=config.within_session.seed,
        n_splits=config.within_session.n_folds,
        overwrite=True,
        hdf5_path=None,
    )
    scores = evaluation.process(pipelines)
    scores["subject"] = scores["subject"].astype(int)
    summary = (
        scores.groupby(["pipeline", "subject"], as_index=False)["score"]
        .mean()
        .rename(columns={"pipeline": "model", "score": "accuracy"})
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="results/tables/moabb_reference_within_session.csv")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    out = Path(args.output)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite")
    config = load_config(args.config)
    summary = moabb_reference(config)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    note = {
        "source": "moabb.evaluations.WithinSessionEvaluation run locally",
        "moabb_version": version("moabb"),
        "dataset": config.dataset.code,
        "n_splits": config.within_session.n_folds,
        "random_state": config.within_session.seed,
        "config_hash": config.data_hash(),
        "caveat": "MOABB draws its own folds; small per-subject differences are expected.",
    }
    out.with_suffix(".provenance.json").write_text(json.dumps(note, indent=2))
    logging.info("Wrote %d subject-level reference rows to %s", len(summary), out)


if __name__ == "__main__":
    main()
