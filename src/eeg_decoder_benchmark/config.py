"""Validated, immutable experiment configuration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class DatasetConfig:
    code: str
    subjects: tuple[int, ...]
    sessions: tuple[str, ...]
    runs_per_session: int
    trials_per_run_per_class: int
    classes: tuple[str, ...]
    channels: tuple[str, ...]
    sfreq: float

    @property
    def trials_per_session(self) -> int:
        return self.runs_per_session * self.trials_per_run_per_class * len(self.classes)


@dataclass(frozen=True)
class PreprocessingConfig:
    fmin: float
    fmax: float
    tmin: float
    tmax: float | None
    baseline: tuple[float, float] | None
    resample: float | None


@dataclass(frozen=True)
class WithinSessionConfig:
    n_folds: int
    seed: int


@dataclass(frozen=True)
class CrossSubjectConfig:
    calibration_fraction: float


@dataclass(frozen=True)
class ModelConfig:
    csp_components: int
    covariance_estimator: str
    logistic_c: float
    eegnet_seeds: tuple[int, ...]
    eegnet_epochs: int
    eegnet_batch_size: int
    eegnet_learning_rate: float
    eegnet_weight_decay: float
    eegnet_patience: int
    ea_regularization: float
    # Within-session folds have ~184 fitting trials (3 batches/epoch), so patience 15 stops
    # training after a few dozen optimiser steps. These apply only to that protocol.
    eegnet_within_epochs: int = 300
    eegnet_within_patience: int = 50


@dataclass(frozen=True)
class PathsConfig:
    cache_dir: str
    results_dir: str


@dataclass(frozen=True)
class Config:
    dataset: DatasetConfig
    preprocessing: PreprocessingConfig
    within_session: WithinSessionConfig
    cross_subject: CrossSubjectConfig
    models: ModelConfig
    paths: PathsConfig

    def data_hash(self) -> str:
        """Hash of every setting that changes the cached arrays."""
        payload = {"dataset": asdict(self.dataset), "preprocessing": asdict(self.preprocessing)}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def _build(cls: type, raw: dict, name: str):
    expected = {f.name for f in fields(cls)}
    required = {f.name for f in fields(cls) if f.default is MISSING}
    if not required <= set(raw) <= expected:
        raise ValueError(
            f"Section '{name}': missing {sorted(required - set(raw))}, "
            f"unknown {sorted(set(raw) - expected)}"
        )
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    sections = {
        "dataset": DatasetConfig,
        "preprocessing": PreprocessingConfig,
        "within_session": WithinSessionConfig,
        "cross_subject": CrossSubjectConfig,
        "models": ModelConfig,
        "paths": PathsConfig,
    }
    if set(raw) != set(sections):
        raise ValueError(f"Config sections must be exactly {sorted(sections)}")
    config = Config(**{name: _build(cls, raw[name], name) for name, cls in sections.items()})
    if not config.models.eegnet_seeds or config.models.eegnet_epochs < 1:
        raise ValueError("At least one EEGNet seed and positive epochs are required")
    if not 2 <= config.models.csp_components <= len(config.dataset.channels):
        raise ValueError("csp_components must be between 2 and the number of EEG channels")
    if config.models.logistic_c <= 0 or config.models.eegnet_learning_rate <= 0:
        raise ValueError("Classifier regularization and EEGNet learning rate must be positive")
    if config.models.eegnet_weight_decay < 0 or config.models.eegnet_batch_size < 1:
        raise ValueError("EEGNet weight decay must be non-negative and batch size positive")
    if config.models.eegnet_within_epochs < 1 or config.models.eegnet_within_patience < 1:
        raise ValueError("Within-session EEGNet epochs and patience must be positive")
    if config.models.eegnet_patience < 1 or config.models.ea_regularization <= 0:
        raise ValueError("EEGNet patience and EA regularization must be positive")
    if not 0 < config.cross_subject.calibration_fraction < 1:
        raise ValueError("calibration_fraction must be strictly between 0 and 1")
    if not 0 < config.preprocessing.fmin < config.preprocessing.fmax < config.dataset.sfreq / 2:
        raise ValueError("Band-pass must satisfy 0 < fmin < fmax < Nyquist")
    return config
