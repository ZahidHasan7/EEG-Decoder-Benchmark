"""Create a Markdown summary from an existing experiment result CSV."""

import argparse
from pathlib import Path

from eeg_decoder_benchmark.reporting.generate_report import generate_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="paper/generated_results_summary.md")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if Path(args.output).exists() and not args.overwrite:
        raise SystemExit(f"{args.output} exists; pass --overwrite")
    generate_report(args.input, args.output)
    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
