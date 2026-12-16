"""Paired effect-size summaries and Holm family-wise correction."""

import numpy as np
from statsmodels.stats.multitest import multipletests


def paired_effect_size(a, b) -> float:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if d.ndim != 1 or len(d) < 2:
        raise ValueError("Need at least two paired observations")
    sd = d.std(ddof=1)
    return (
        float(d.mean() / sd)
        if sd
        else (float("inf") if d.mean() > 0 else (float("-inf") if d.mean() < 0 else 0.0))
    )


def holm_correction(p_values):
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or np.any((values < 0) | (values > 1)):
        raise ValueError("p-values must be a 1-D array in [0,1]")
    reject, adjusted, _, _ = multipletests(values, method="holm")
    return {"reject": reject.tolist(), "p_adjusted": adjusted.tolist()}
