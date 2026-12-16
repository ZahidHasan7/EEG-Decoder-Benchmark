"""Exact paired sign-flip permutation tests at participant level."""

from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import t


def paired_sign_flip(a, b, alternative: str = "two-sided") -> dict:
    """Exact sign-flip test of paired subject differences (n <= 20 recommended)."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 2:
        raise ValueError("Inputs must be paired 1-D arrays with >=2 subjects")
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("Invalid alternative")
    d = x - y
    observed = float(np.mean(d))
    n = len(d)
    if n > 20:
        raise ValueError(
            "Exact enumeration is limited to 20 pairs; use a documented Monte Carlo procedure"
        )
    values = np.fromiter(
        (np.mean(d * np.asarray(signs)) for signs in itertools.product((-1, 1), repeat=n)), float
    )
    if alternative == "two-sided":
        p = float(np.mean(np.abs(values) >= abs(observed) - 1e-15))
    elif alternative == "greater":
        p = float(np.mean(values >= observed - 1e-15))
    else:
        p = float(np.mean(values <= observed + 1e-15))
    sd = float(np.std(d, ddof=1))
    dz = (
        observed / sd
        if sd > 0
        else (float("inf") if observed > 0 else (float("-inf") if observed < 0 else 0.0))
    )
    se = sd / np.sqrt(n)
    critical = float(t.ppf(0.975, n - 1))
    return {
        "n_subjects": n,
        "mean_paired_difference": observed,
        "median_paired_difference": float(np.median(d)),
        "cohens_dz": dz,
        "p_value": p,
        "ci95_low": observed - critical * se,
        "ci95_high": observed + critical * se,
    }
