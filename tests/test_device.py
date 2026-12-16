import pytest

torch = pytest.importorskip("torch")
from eeg_decoder_benchmark.training.device import (  # noqa: E402
    compare_cpu_mps,
    environment_report,
    select_device,
)


def test_device_selection_has_cpu_fallback():
    device = select_device(prefer_mps=False)
    assert device.type == "cpu"
    assert "mps_available" in environment_report()


def test_cpu_mps_check_reports_unavailable_or_numerics():
    model = torch.nn.Linear(5, 4)
    result = compare_cpu_mps(model, torch.ones(3, 5))
    assert "mps_available" in result
    if not result["mps_available"]:
        assert result["reason"] == "MPS unavailable"
    else:
        assert 0.0 <= result["prediction_agreement"] <= 1.0
