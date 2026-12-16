"""Compare a local subject-level table against a user-supplied reference CSV."""

import argparse
from pathlib import Path

import pandas as pd

from eeg_decoder_benchmark.evaluation.benchmark_comparison import compare_to_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observed", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", default="results/tables/benchmark_comparison.csv")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if Path(args.output).exists() and not args.overwrite:
        raise SystemExit(f"{args.output} exists; pass --overwrite")
    comparison = compare_to_reference(pd.read_csv(args.observed), pd.read_csv(args.reference))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(out, index=False)
    print(f"Comparison written to {out}")


if __name__ == "__main__":
    main()
