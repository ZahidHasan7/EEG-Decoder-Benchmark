"""Generate a conservative Markdown report from recorded result tables."""

from pathlib import Path

import pandas as pd


def generate_report(results_csv: str | Path, output: str | Path) -> None:
    data = pd.read_csv(results_csv)
    required = {"model", "protocol", "accuracy"}
    if not required <= set(data):
        raise ValueError(f"Results table missing {required - set(data)}")
    if "subject" in data:
        participant_scores = data.groupby(["protocol", "model", "subject"], as_index=False)[
            "accuracy"
        ].mean()
        summary = (
            participant_scores.groupby(["protocol", "model"])["accuracy"]
            .agg(["count", "mean", "std"])
            .reset_index()
        )
    else:
        summary = (
            data.groupby(["protocol", "model"])["accuracy"]
            .agg(["count", "mean", "std"])
            .reset_index()
        )
    lines = [
        "# EEG Decoder Benchmark — Automated Results Summary",
        "",
        "> This report summarizes only the supplied result table. "
        "It does not establish clinical validity or scientific novelty.",
        "",
        "## Recorded results",
        "",
        summary.to_markdown(index=False),
        "",
        "## Interpretation constraints",
        "",
        "- Treat participants, not trials, as the independent units for inferential comparisons.",
        "- Keep source-only and calibration-aware protocols separate.",
        "- Report per-participant variability and all exclusions.",
        "- Do not infer statistical significance from mean scores alone.",
        "- Document preprocessing, software versions, seeds, and hardware.",
        "",
    ]
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
