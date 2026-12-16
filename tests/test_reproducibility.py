import numpy as np

from eeg_decoder_benchmark.training.reproducibility import set_global_seed


def test_global_seed_reproduces_numpy():
    import pytest

    pytest.importorskip("torch")
    set_global_seed(123)
    first = np.random.random(4)
    set_global_seed(123)
    second = np.random.random(4)
    np.testing.assert_array_equal(first, second)
