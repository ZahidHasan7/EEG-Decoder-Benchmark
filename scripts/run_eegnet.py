"""Run EEGNet with five configured seeds and validation-only early stopping."""

import argparse
from dataclasses import asdict
from pathlib import Path

from eeg_decoder_benchmark.config import load_config
from eeg_decoder_benchmark.data.loader import concatenate, load_cached_subject
from eeg_decoder_benchmark.evaluation.eegnet import run_eegnet_loso, run_eegnet_within_session
from eeg_decoder_benchmark.training.reproducibility import environment_metadata, write_run_manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument(
        "--protocol", choices=["within_session", "source_only", "calibration"], required=True
    )
    p.add_argument("--output")
    p.add_argument("--ea", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        help="Run only these participants (diagnostic runs; write to a separate --output)",
    )
    a = p.parse_args()
    cfg = load_config(a.config)
    out = Path(a.output or f"results/tables/eegnet_{a.protocol}{'_ea' if a.ea else ''}.csv")
    summary_out = out.with_name(out.stem + "_seed_summary.csv")
    if (out.exists() or summary_out.exists()) and not a.overwrite:
        raise SystemExit(f"{out} or {summary_out} exists; pass --overwrite")
    manifest = out.with_suffix(".manifest.json")
    run_id = write_run_manifest(manifest, asdict(cfg), environment_metadata())
    subjects = a.subjects or list(cfg.dataset.subjects)
    if a.subjects and not a.output:
        raise SystemExit(
            "--subjects needs an explicit --output so full-run tables are not replaced"
        )
    if a.protocol != "within_session" and len(subjects) < 2:
        raise SystemExit("Cross-subject protocols need at least two participants")
    data = concatenate([load_cached_subject(cfg, s) for s in subjects])
    settings = {
        "epochs": cfg.models.eegnet_epochs,
        "batch_size": cfg.models.eegnet_batch_size,
        "learning_rate": cfg.models.eegnet_learning_rate,
        "weight_decay": cfg.models.eegnet_weight_decay,
        "patience": cfg.models.eegnet_patience,
        "run_id": run_id,
        "ea_regularization": cfg.models.ea_regularization,
    }
    if a.ea and a.protocol != "calibration":
        raise SystemExit("--ea is available only with --protocol calibration")
    if a.protocol == "within_session":
        settings["epochs"] = cfg.models.eegnet_within_epochs
        settings["patience"] = cfg.models.eegnet_within_patience
        result = run_eegnet_within_session(
            data,
            cfg.within_session.n_folds,
            cfg.within_session.seed,
            cfg.models.eegnet_seeds,
            settings,
        )
    else:
        result = run_eegnet_loso(
            data,
            None if a.protocol == "source_only" else cfg.cross_subject.calibration_fraction,
            cfg.models.eegnet_seeds,
            settings,
            a.ea,
        )
    result["run_id"] = run_id
    result["config_hash"] = cfg.data_hash()
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    metrics = [
        column
        for column in (
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "training_seconds",
            "epochs_trained",
        )
        if column in result
    ]
    group = [
        column
        for column in ("subject", "session", "fold", "model", "protocol", "run_id", "config_hash")
        if column in result
    ]
    summary = result.groupby(group)[metrics].agg(["mean", "std"]).reset_index()
    summary.to_csv(out.with_name(out.stem + "_seed_summary.csv"), index=False)
    print(f"Saved {len(result)} seed/fold rows and seed summary to {out}")


if __name__ == "__main__":
    main()
