"""Check loaded data against the declared dataset specification."""

from __future__ import annotations

import numpy as np

from ..config import Config
from .loader import EpochData


class DatasetValidationError(ValueError):
    pass


def validate(data: EpochData, config: Config, subjects: tuple[int, ...]) -> list[dict]:
    """Raise listing every problem found; otherwise return one summary row per session."""
    spec, problems, rows = config.dataset, [], []
    meta = data.metadata
    if not (len(data.X) == len(data.y) == len(meta)):
        raise DatasetValidationError("X, y and metadata lengths differ")
    if data.ch_names != spec.channels:
        problems.append(f"channel names/order differ: {data.ch_names}")
    if data.X.ndim != 3 or data.X.shape[1] != len(spec.channels):
        problems.append(f"unexpected array shape {data.X.shape}")
    if data.sfreq != (config.preprocessing.resample or spec.sfreq):
        problems.append(f"unexpected sampling frequency {data.sfreq}")
    if not np.isfinite(data.X).all():
        problems.append("non-finite samples present")
    elif (data.X.std(axis=-1) == 0).any():
        problems.append("flat channel within at least one trial")
    if not set(np.unique(data.y)) <= set(range(len(spec.classes))):
        problems.append("labels outside the declared classes")
    if meta.trial_id.duplicated().any():
        problems.append("duplicate trial identifiers")
    if set(meta.subject) != set(subjects):
        problems.append(f"subjects {sorted(set(meta.subject))} != {sorted(subjects)}")

    per_class = spec.runs_per_session * spec.trials_per_run_per_class
    for subject in subjects:
        sessions = set(meta.session[meta.subject == subject])
        if sessions != set(spec.sessions):
            problems.append(f"S{subject}: sessions {sorted(sessions)}")
        for session in sorted(sessions):
            mask = ((meta.subject == subject) & (meta.session == session)).to_numpy()
            counts = np.bincount(data.y[mask], minlength=len(spec.classes))
            runs = meta.run[mask]
            if counts.tolist() != [per_class] * len(spec.classes):
                problems.append(f"S{subject} {session}: class counts {counts.tolist()}")
            if runs.nunique() != spec.runs_per_session:
                problems.append(f"S{subject} {session}: {runs.nunique()} runs")
            # Calibration is the *first* trials, so row order must follow run order.
            if not runs.astype(int).is_monotonic_increasing:
                problems.append(f"S{subject} {session}: runs out of chronological order")
            rows.append(
                {
                    "subject": subject,
                    "session": session,
                    "n_trials": int(mask.sum()),
                    **{f"n_{c}": int(n) for c, n in zip(spec.classes, counts, strict=False)},
                }
            )
    if problems:
        raise DatasetValidationError("\n".join(problems))
    return rows
