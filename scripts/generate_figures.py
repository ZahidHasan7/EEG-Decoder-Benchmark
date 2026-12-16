"""Generate participant-level, protocol and confusion-matrix plots."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

from eeg_decoder_benchmark.visualization.benchmark_plots import plot_protocol_comparison
from eeg_decoder_benchmark.visualization.confusion_matrices import save_confusion_matrix
from eeg_decoder_benchmark.visualization.subject_plots import plot_subject_performance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="results/figures")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    data = pd.read_csv(args.input)
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"{output_dir} is not empty; pass --overwrite")
    plot_subject_performance(data, output_dir / "subject_performance.png")
    if "protocol" in data:
        plot_protocol_comparison(data, output_dir / "protocol_comparison.png")
    if {"model", "y_true", "y_pred"} <= set(data):
        for model_name, group in data.groupby("model"):
            truth: list[int] = []
            predictions: list[int] = []
            for row in group.itertuples(index=False):
                truth.extend(json.loads(row.y_true))
                predictions.extend(json.loads(row.y_pred))
            matrix = confusion_matrix(truth, predictions, labels=[0, 1, 2, 3])
            save_confusion_matrix(
                matrix,
                ["Left hand", "Right hand", "Feet", "Tongue"],
                output_dir / f"confusion_matrix_{model_name}.png",
            )
    print(f"Figures saved under {output_dir}")


if __name__ == "__main__":
    main()
