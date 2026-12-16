from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eeg_decoder_benchmark.config import load_config
from eeg_decoder_benchmark.data.loader import EpochData

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def config():
    return load_config(ROOT / "configs" / "default.yaml")


@pytest.fixture
def data(config):
    """Synthetic data with the real trial structure and very short epochs."""
    spec, rng = config.dataset, np.random.default_rng(0)
    y, rows = [], []
    for subject in spec.subjects:
        for session in spec.sessions:
            for run in range(spec.runs_per_session):
                labels = rng.permutation(np.repeat(np.arange(4), spec.trials_per_run_per_class))
                for t, label in enumerate(labels):
                    y.append(label)
                    rows.append((subject, session, str(run), f"{subject}_{session}_{run}_{t}"))
    meta = pd.DataFrame(rows, columns=["subject", "session", "run", "trial_id"])
    X = rng.standard_normal((len(y), len(spec.channels), 8)).astype(np.float32)
    return EpochData(X, np.array(y), meta, spec.channels, spec.sfreq)
