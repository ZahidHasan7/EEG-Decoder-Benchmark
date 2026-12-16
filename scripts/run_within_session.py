"""Run within-session classical baselines; EEGNet is run separately per configured seed."""

import argparse
import logging
from dataclasses import asdict
from pathlib import Path

from eeg_decoder_benchmark.config import load_config
from eeg_decoder_benchmark.data.loader import concatenate, load_cached_subject
from eeg_decoder_benchmark.evaluation.within_session import run_classical_within_session
from eeg_decoder_benchmark.training.reproducibility import environment_metadata, write_run_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="results/tables/within_session_classical.csv")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config)
    out = Path(args.output)
    summary_out = out.with_name(out.stem + "_subject_summary.csv")
    if (out.exists() or summary_out.exists()) and not args.overwrite:
        raise SystemExit(f"{out} or {summary_out} exists; pass --overwrite")
    manifest = out.with_suffix(".manifest.json")
    run_id = write_run_manifest(manifest, asdict(cfg), environment_metadata())
    data = concatenate([load_cached_subject(cfg, s) for s in cfg.dataset.subjects])
    result = run_classical_within_session(data, cfg)
    result["run_id"] = run_id
    result["config_hash"] = cfg.data_hash()
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    subject_summary = result.groupby(["subject", "model"], as_index=False)[
        ["accuracy", "balanced_accuracy", "macro_f1"]
    ].mean()
    subject_summary["run_id"] = run_id
    subject_summary["config_hash"] = cfg.data_hash()
    subject_summary.to_csv(summary_out, index=False)
    logging.info(
        "Wrote %d fold rows and %d participant summaries", len(result), len(subject_summary)
    )


if __name__ == "__main__":
    main()
