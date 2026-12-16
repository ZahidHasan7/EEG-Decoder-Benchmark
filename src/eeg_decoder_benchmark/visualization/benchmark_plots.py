"""Protocol and adaptation comparison plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_protocol_comparison(frame: pd.DataFrame, output: str | Path, metric="accuracy") -> None:
    pivot = frame.groupby(["protocol", "model"])[metric].mean().unstack("model")
    ax = pivot.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel(metric)
    ax.set_xlabel("Evaluation protocol")
    ax.figure.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(output, dpi=200)
    plt.close(ax.figure)
