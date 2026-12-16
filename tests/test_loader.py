"""Run the real MOABB paradigm on synthetic recordings (no download)."""

import dataclasses

import mne
import numpy as np
from moabb.datasets import BNCI2014_001

from eeg_decoder_benchmark.data.loader import load_cached_subject, load_subject
from eeg_decoder_benchmark.data.preprocessing import build_paradigm
from eeg_decoder_benchmark.data.validation import validate


class SyntheticBNCI(BNCI2014_001):
    def _get_single_subject_data(self, subject):
        rng = np.random.default_rng(subject)
        names = [
            *"Fz FC3 FC1 FCz FC2 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP1 CPz CP2 CP4".split(),
            *"P1 Pz P2 POz EOG1 EOG2 EOG3".split(),
        ]
        info = mne.create_info([*names, "stim"], 250.0, ["eeg"] * 22 + ["eog"] * 3 + ["stim"])
        sessions = {}
        for session in ("0train", "1test"):
            runs = {}
            for run in range(6):
                signal = rng.standard_normal((26, 48 * 2000 + 500)) * 1e-5
                signal[-1] = 0
                codes = rng.permutation(np.repeat([1, 2, 3, 4], 12))
                signal[-1, np.arange(48) * 2000 + 250] = codes
                runs[str(run)] = mne.io.RawArray(signal, info, verbose=False)
            sessions[session] = runs
        return sessions


def test_loader_and_cache_round_trip(config, tmp_path):
    cfg = dataclasses.replace(
        config, paths=dataclasses.replace(config.paths, cache_dir=str(tmp_path))
    )
    data = load_cached_subject(cfg, 1, SyntheticBNCI())
    assert data.X.shape == (576, 22, 1001)
    validate(data, cfg, (1,))
    again = load_cached_subject(cfg, 1, dataset=None)  # must be served from the cache
    assert np.array_equal(again.X, data.X)
    assert again.metadata.trial_id.tolist() == data.metadata.trial_id.tolist()


def test_matches_moabb_array_output(config):
    """Our epochs path must give the arrays and labels MOABB's benchmark sees."""
    ours = load_subject(config, 1, SyntheticBNCI())
    X, labels, _ = build_paradigm(config).get_data(SyntheticBNCI(), subjects=[1])
    np.testing.assert_allclose(ours.X, X, rtol=1e-6)
    assert [config.dataset.classes[i] for i in ours.y] == list(labels)
