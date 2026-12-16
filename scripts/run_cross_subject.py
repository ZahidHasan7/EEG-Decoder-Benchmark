"""Run classical LOSO baselines under a single explicit information-access contract."""

import argparse
import logging
from dataclasses import asdict
from pathlib import Path

from eeg_decoder_benchmark.config import load_config
from eeg_decoder_benchmark.data.loader import concatenate, load_cached_subject
from eeg_decoder_benchmark.evaluation.cross_subject import run_classical_loso
from eeg_decoder_benchmark.training.reproducibility import environment_metadata, write_run_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--protocol", choices=["source_only", "calibration"], required=True)
    parser.add_argument("--ea", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config)
    fraction = None if args.protocol == "source_only" else cfg.cross_subject.calibration_fraction
    if args.ea and fraction is None:
        raise SystemExit("--ea requires --protocol calibration")
    out = Path(
        args.output or f"results/tables/loso_{args.protocol}_{'ea' if args.ea else 'unaligned'}.csv"
    )
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite")
    manifest = out.with_suffix(".manifest.json")
    run_id = write_run_manifest(manifest, asdict(cfg), environment_metadata())
    data = concatenate([load_cached_subject(cfg, s) for s in cfg.dataset.subjects])
    result = run_classical_loso(data, fraction, args.ea, cfg.models)
    result["run_id"] = run_id
    result["config_hash"] = cfg.data_hash()
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    logging.info("Wrote %d subject-model rows to %s", len(result), out)


if __name__ == "__main__":
    main()
