"""Paired within-session vs cross-subject comparison (research question 2)."""

from __future__ import annotations

import pandas as pd

from .permutation import paired_sign_flip


def protocol_gap_tests(
    frame: pd.DataFrame,
    metric: str = "accuracy",
    reference: str = "within_session",
    alignment: str = "none",
) -> list[dict]:
    """Test, per model, each other protocol against ``reference`` with subjects as units.

    Rows are first averaged within subject (over sessions, folds and seeds), so each
    participant contributes one value per protocol. Only unaligned rows are used when an
    ``alignment`` column exists, so the gap reflects the protocol, not Euclidean Alignment.
    Note that the calibration protocol scores a different trial subset (the first
    calibration trials are excluded), which should be stated when reporting.
    """
    required = {"subject", "model", "protocol", metric}
    if not required <= set(frame):
        raise ValueError(f"Input needs columns: {sorted(required)}")
    data = frame
    if "alignment" in data:
        data = data[data["alignment"].fillna(alignment) == alignment]
    subject_level = data.groupby(["model", "protocol", "subject"], as_index=False)[metric].mean()
    results = []
    for model, model_frame in subject_level.groupby("model"):
        paired = model_frame.pivot(index="subject", columns="protocol", values=metric)
        if reference not in paired:
            continue
        for protocol in sorted(c for c in paired.columns if c != reference):
            both = paired[[reference, protocol]].dropna()
            if len(both) < 2:
                continue
            test = paired_sign_flip(both[reference].to_numpy(), both[protocol].to_numpy())
            results.append(
                {
                    "comparison_type": "protocol_gap",
                    "protocol": f"{reference} vs {protocol}",
                    "condition": model,
                    "model_a": reference,
                    "model_b": protocol,
                    **test,
                }
            )
    return results
