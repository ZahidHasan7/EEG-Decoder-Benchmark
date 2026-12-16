import dataclasses

import numpy as np
import pytest

from eeg_decoder_benchmark.data.validation import DatasetValidationError, validate


def test_valid_structure_passes(data, config):
    rows = validate(data, config, config.dataset.subjects)
    assert len(rows) == 18
    assert {r["n_trials"] for r in rows} == {288}
    assert {r["n_tongue"] for r in rows} == {72}


def _nan(d):
    d.X[0, 0, 0] = np.nan


def _label(d):
    d.y[0] = (d.y[0] + 1) % 4


def _duplicate(d):
    d.metadata.loc[1, "trial_id"] = d.metadata.loc[0, "trial_id"]


def _session(d):
    d.metadata.loc[d.metadata.session == "1test", "session"] = "other"


def _order(d):
    d.metadata.loc[0, "run"] = "5"


def _channels(d):
    d.ch_names = d.ch_names[::-1]


@pytest.mark.parametrize("corrupt", [_nan, _label, _duplicate, _session, _order, _channels])
def test_corruption_is_detected(data, config, corrupt):
    corrupt(data)
    with pytest.raises(DatasetValidationError):
        validate(data, config, config.dataset.subjects)


def test_missing_trial_is_detected(data, config):
    short = dataclasses.replace(
        data, X=data.X[1:], y=data.y[1:], metadata=data.metadata.iloc[1:].reset_index(drop=True)
    )
    with pytest.raises(DatasetValidationError, match="class counts"):
        validate(short, config, config.dataset.subjects)
