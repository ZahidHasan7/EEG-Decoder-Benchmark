"""Run participant-level paired tests for decoder and EA comparisons."""

import argparse
import json
from pathlib import Path

import pandas as pd

from eeg_decoder_benchmark.statistics.effect_sizes import holm_correction
from eeg_decoder_benchmark.statistics.permutation import paired_sign_flip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        help="Combined results CSV; include all conditions to compare them",
    )
    parser.add_argument("--metric", default="accuracy")
    parser.add_argument("--group", default="protocol")
    parser.add_argument("--output", default="results/tables/statistics.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise SystemExit(f"{output} exists; pass --overwrite")
    frame = pd.read_csv(args.input)
    required = {"subject", "model", args.metric}
    if not required <= set(frame):
        raise SystemExit(f"Input needs columns: {sorted(required)}")
    if args.group in frame:
        groups = frame[args.group].dropna().unique().tolist()
    else:
        groups = [None]
    results = []
    for protocol in groups:
        subset = (
            frame[frame[args.group] == protocol].copy() if protocol is not None else frame.copy()
        )
        # Average folds and seeds within participant/model/condition before inference.
        condition_columns = [column for column in ("alignment",) if column in subset]
        aggregate_keys = ["subject", "model", *condition_columns]
        aggregated = subset.groupby(aggregate_keys)[args.metric].mean().reset_index()
        for condition_values, condition_frame in _condition_groups(aggregated, condition_columns):
            models = sorted(condition_frame.model.unique())
            for index, model_a in enumerate(models):
                for model_b in models[index + 1 :]:
                    paired = condition_frame.pivot(
                        index="subject", columns="model", values=args.metric
                    )
                    paired = paired.dropna(subset=[model_a, model_b])
                    test = paired_sign_flip(paired[model_a].to_numpy(), paired[model_b].to_numpy())
                    results.append(
                        {
                            "comparison_type": "decoder",
                            "protocol": protocol,
                            "condition": condition_values,
                            "model_a": model_a,
                            "model_b": model_b,
                            **test,
                        }
                    )
        # Directly test EA versus no alignment for each decoder, if both are present.
        if "alignment" in aggregated:
            for model in sorted(aggregated.model.unique()):
                model_frame = aggregated[aggregated.model == model]
                paired = model_frame.pivot(index="subject", columns="alignment", values=args.metric)
                if {"none", "euclidean"} <= set(paired.columns):
                    paired = paired.dropna(subset=["euclidean", "none"])
                    test = paired_sign_flip(
                        paired["euclidean"].to_numpy(), paired["none"].to_numpy()
                    )
                    results.append(
                        {
                            "comparison_type": "euclidean_alignment",
                            "protocol": protocol,
                            "condition": model,
                            "model_a": "euclidean",
                            "model_b": "none",
                            **test,
                        }
                    )
    correction = (
        holm_correction([row["p_value"] for row in results])
        if results
        else {"p_adjusted": [], "reject": []}
    )
    for row, adjusted, reject in zip(
        results, correction["p_adjusted"], correction["reject"], strict=True
    ):
        row["p_holm"] = adjusted
        row["reject_holm"] = reject
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))
    print(f"Wrote {len(results)} paired comparisons to {output}")


def _condition_groups(frame: pd.DataFrame, condition_columns: list[str]):
    if not condition_columns:
        yield None, frame
        return
    for values, group in frame.groupby(condition_columns):
        if not isinstance(values, tuple):
            values = (values,)
        yield dict(zip(condition_columns, values, strict=True)), group


if __name__ == "__main__":
    main()
