"""End-to-end checks that need no download.

1. The real MOABB paradigm and loader run on MOABB's synthetic ``FakeDataset``.
2. A positive control: decoders must find a planted class-specific rhythm.
3. A negative control: with permuted labels, the same pipeline must fall to chance.

Controls 2 and 3 are the minimum evidence that the evaluation code can tell a real
effect from no effect; a benchmark that passes only one of them is not trustworthy.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from eeg_decoder_benchmark.data.loader import EpochData, load_subject
from eeg_decoder_benchmark.evaluation.cross_subject import run_classical_loso
from eeg_decoder_benchmark.evaluation.within_session import run_classical_within_session

CHANCE = 0.25


def _planted(config, n_subjects=3, shuffle_labels=False, seed=0) -> EpochData:
    """Mu-band (10 Hz) bursts whose channel depends on the class, plus noise."""
    rng = np.random.default_rng(seed)
    sfreq, n_samples = 250.0, 500
    t = np.arange(n_samples) / sfreq
    n_channels = len(config.dataset.channels)
    # Class k modulates one channel; indices of C3, C4, Cz and Fz in the config.
    names = list(config.dataset.channels)
    source = [names.index(c) for c in ("C3", "C4", "Cz", "Fz")]
    X, y, rows = [], [], []
    for subject in range(1, n_subjects + 1):
        for session in ("0train", "1test"):
            for trial in range(48):
                label = trial % 4
                x = rng.standard_normal((n_channels, n_samples))
                phase = rng.uniform(0, 2 * np.pi)
                x[source[label]] += 3.0 * np.sin(2 * np.pi * 10 * t + phase)
                X.append(x)
                y.append(label)
                rows.append((subject, session, "0", f"S{subject}_{session}_t{trial:03d}"))
    y = np.array(y)
    if shuffle_labels:
        y = rng.permutation(y)
    meta = pd.DataFrame(rows, columns=["subject", "session", "run", "trial_id"])
    return EpochData(np.array(X, dtype=np.float32), y, meta, tuple(names), sfreq)


def test_moabb_paradigm_and_loader_run_offline(config):
    fake = pytest.importorskip("moabb.datasets.fake")
    dataset = fake.FakeDataset(
        event_list=tuple(config.dataset.classes),
        n_subjects=1,
        n_sessions=2,
        n_runs=1,
        channels=tuple(config.dataset.channels),
        sfreq=250,
        duration=60,
        n_events=24,
        seed=0,
    )
    # FakeDataset epochs are shorter than the real [2, 6] s task window.
    cfg = replace(config, preprocessing=replace(config.preprocessing, tmax=2.0))
    data = load_subject(cfg, 1, dataset=dataset)
    assert data.X.ndim == 3 and data.X.shape[1] == len(cfg.dataset.channels)
    assert set(np.unique(data.y)) <= set(range(len(cfg.dataset.classes)))
    assert data.metadata.trial_id.is_unique
    assert set(data.metadata.session) == {"0", "1"}


def test_positive_control_within_session(config):
    result = run_classical_within_session(_planted(config), config)
    by_model = result.groupby("model").accuracy.mean()
    assert (by_model > 0.8).all(), by_model


def test_negative_control_within_session(config):
    result = run_classical_within_session(_planted(config, shuffle_labels=True), config)
    by_model = result.groupby("model").accuracy.mean()
    # 3 subjects x 2 sessions x 5 folds: mean of permuted-label accuracy stays near 0.25.
    assert (by_model.sub(CHANCE).abs() < 0.1).all(), by_model


def test_positive_and_negative_control_cross_subject(config):
    real = run_classical_loso(_planted(config), None, False, config.models)
    shuffled = run_classical_loso(_planted(config, shuffle_labels=True), None, False, config.models)
    assert (real.groupby("model").accuracy.mean() > 0.6).all()
    assert (shuffled.groupby("model").accuracy.mean().sub(CHANCE).abs() < 0.12).all()


def test_moabb_reference_script_schema(config):
    import importlib.util
    from pathlib import Path

    fake = pytest.importorskip("moabb.datasets.fake")
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_moabb_reference.py"
    spec = importlib.util.spec_from_file_location("run_moabb_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = replace(
        config,
        dataset=replace(config.dataset, subjects=(1, 2)),
        preprocessing=replace(config.preprocessing, tmax=2.0),
    )
    dataset = fake.FakeDataset(
        event_list=tuple(cfg.dataset.classes),
        n_subjects=2,
        n_sessions=2,
        n_runs=1,
        channels=tuple(cfg.dataset.channels),
        sfreq=250,
        duration=60,
        n_events=40,
        seed=0,
    )
    summary = module.moabb_reference(cfg, dataset)
    assert list(summary.columns) == ["model", "subject", "accuracy"]
    assert set(summary.model) == {"csp_lda", "tangent_logistic"}
    assert sorted(summary.subject.unique()) == [1, 2]


def test_eegnet_loso_rows_record_alignment(config, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("braindecode")
    from eeg_decoder_benchmark.evaluation.eegnet import run_eegnet_loso

    monkeypatch.chdir(tmp_path)  # training logs go to ./results/logs
    data = _planted(config, n_subjects=3)
    settings = {"epochs": 1, "batch_size": 32, "learning_rate": 1e-3, "patience": 1}
    for use_ea, label in ((False, "none"), (True, "euclidean")):
        result = run_eegnet_loso(data, 0.2, (11,), settings, use_ea)
        assert set(result.alignment) == {label}
        assert len(result) == 3
