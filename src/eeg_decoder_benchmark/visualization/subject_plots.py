"""Participant-level performance plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_subject_performance(frame: pd.DataFrame, output: str | Path, metric="accuracy") -> None:
    required = {"subject", "model", metric}
    if not required <= set(frame):
        raise ValueError(f"Missing columns: {required - set(frame)}")
    pivot = frame.groupby(["subject", "model"])[metric].mean().unstack("model")
    ax = pivot.plot(kind="bar", figsize=(10, 5))
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_xlabel("Subject")
    ax.figure.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(output, dpi=200)
    plt.close(ax.figure)
