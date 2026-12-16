"""Load epochs through MOABB, keeping trial identity and chronological order."""

from __future__ import annotations

import hashlib
import json
import logging
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from moabb.datasets import BNCI2014_001

from ..config import Config
from .preprocessing import build_paradigm

LOGGER = logging.getLogger(__name__)
PACKAGES = (
    "moabb",
    "mne",
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "pyriemann",
    "torch",
    "braindecode",
)


@dataclass
class EpochData:
    X: np.ndarray  # (trials, channels, samples), microvolts, float32
    y: np.ndarray  # integer labels in config class order
    metadata: pd.DataFrame  # subject, session, run, trial_id
    ch_names: tuple[str, ...]
    sfreq: float


def load_subject(config: Config, subject: int, dataset=None) -> EpochData:
    dataset = dataset or BNCI2014_001()
    epochs, labels, meta = build_paradigm(config).get_data(
        dataset=dataset, subjects=[subject], return_epochs=True
    )
    mapping = {name: i for i, name in enumerate(config.dataset.classes)}
    y = np.array([mapping[label] for label in labels], dtype=np.int64)
    meta = meta[["subject", "session", "run"]].reset_index(drop=True).copy()
    meta["subject"] = meta["subject"].astype(int)
    meta["session"] = meta["session"].astype(str)
    meta["run"] = meta["run"].astype(str)
    position = meta.groupby(["subject", "session", "run"]).cumcount()
    meta["trial_id"] = [
        f"S{s:02d}_{se}_r{r}_t{t:03d}"
        for s, se, r, t in zip(meta.subject, meta.session, meta.run, position, strict=True)
    ]
    X = (epochs.get_data() * dataset.unit_factor).astype(np.float32)
    return EpochData(X, y, meta, tuple(epochs.ch_names), float(epochs.info["sfreq"]))


def concatenate(parts: list[EpochData]) -> EpochData:
    first = parts[0]
    for part in parts[1:]:
        if (part.ch_names, part.sfreq) != (first.ch_names, first.sfreq):
            raise ValueError("Subjects differ in channel order or sampling frequency")
    return EpochData(
        np.concatenate([p.X for p in parts]),
        np.concatenate([p.y for p in parts]),
        pd.concat([p.metadata for p in parts], ignore_index=True),
        first.ch_names,
        first.sfreq,
    )


def _versions() -> dict[str, str]:
    out = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    for name in PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not installed"
    return out


def load_cached_subject(config: Config, subject: int, dataset=None) -> EpochData:
    """Load from the cache keyed by the preprocessing hash, or build the entry."""
    root = Path(config.paths.cache_dir) / config.data_hash()
    path = root / f"S{subject:02d}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            meta = pd.DataFrame({k: z[k] for k in ("subject", "session", "run", "trial_id")})
            return EpochData(z["X"], z["y"], meta, tuple(z["ch_names"].tolist()), float(z["sfreq"]))
    data = load_subject(config, subject, dataset)
    root.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        X=data.X,
        y=data.y,
        subject=data.metadata.subject.to_numpy(int),
        **{k: data.metadata[k].to_numpy(str) for k in ("session", "run", "trial_id")},
        ch_names=np.array(data.ch_names),
        sfreq=data.sfreq,
    )
    provenance = {
        "config": asdict(config),
        "versions": _versions(),
        "shape": list(data.X.shape),
        "x_sha256": hashlib.sha256(data.X.tobytes()).hexdigest(),
    }
    path.with_suffix(".json").write_text(json.dumps(provenance, indent=2))
    LOGGER.info("Cached subject %d at %s", subject, path)
    return data
