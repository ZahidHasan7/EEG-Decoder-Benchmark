"""Download (via MOABB), cache and validate all subjects, then write a report."""

import argparse
import logging
from pathlib import Path

import pandas as pd

from eeg_decoder_benchmark.config import load_config
from eeg_decoder_benchmark.data.loader import concatenate, load_cached_subject
from eeg_decoder_benchmark.data.validation import validate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    out = Path(config.paths.results_dir) / f"dataset_validation_{config.data_hash()}.csv"
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    # Subject by subject, so that only one recording is in memory during loading.
    rows = []
    for subject in config.dataset.subjects:
        data = load_cached_subject(config, subject)
        rows += validate(concatenate([data]), config, (subject,))
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    logging.info("Validated %d sessions; report at %s", len(rows), out)


if __name__ == "__main__":
    main()
