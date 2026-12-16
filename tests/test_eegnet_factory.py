import pytest


def test_eegnet_factory_requires_optional_dependency_or_builds():
    try:
        from eeg_decoder_benchmark.models.eegnet import build_eegnet

        model = build_eegnet(22, 4, 1001)
    except ImportError:
        pytest.skip("Braindecode deep-learning extra is not installed")
    assert model is not None
