"""Helpers for transparent comparison against external benchmark tables."""

import pandas as pd


def compare_to_reference(
    results: pd.DataFrame, reference: pd.DataFrame, keys=("model", "subject"), metric="accuracy"
) -> pd.DataFrame:
    required = set(keys) | {metric}
    if not required <= set(results) or not required <= set(reference):
        raise ValueError(f"Both tables must contain {sorted(required)}")
    merged = results.merge(
        reference, on=list(keys), suffixes=("_observed", "_reference"), validate="one_to_one"
    )
    merged["difference_percentage_points"] = (
        merged[f"{metric}_observed"] - merged[f"{metric}_reference"]
    ) * 100
    return merged
