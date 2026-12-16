"""Device selection and CPU/MPS numerical diagnostics."""

from __future__ import annotations

import platform

import torch


def select_device(prefer_mps: bool = True) -> torch.device:
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def environment_report() -> dict[str, str | bool]:
    available = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mps_available": available,
        "selected_device": str(select_device()),
    }


def compare_cpu_mps(model: torch.nn.Module, batch: torch.Tensor, atol: float = 1e-4) -> dict:
    """Compare inference with identical weights and float32 inputs."""
    cpu_model = model.to("cpu").eval()
    with torch.no_grad():
        cpu = cpu_model(batch.to("cpu", dtype=torch.float32)).detach().cpu()
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return {
            "mps_available": False,
            "reason": "MPS unavailable",
            "cpu_output_shape": list(cpu.shape),
        }
    try:
        mps_model = model.to("mps").eval()
        with torch.no_grad():
            mps = mps_model(batch.to("mps", dtype=torch.float32)).detach().cpu()
    except (RuntimeError, NotImplementedError) as exc:
        model.to("cpu")
        return {
            "mps_available": True,
            "mps_inference_supported": False,
            "mps_error": str(exc),
            "fallback_device": "cpu",
            "cpu_output_shape": list(cpu.shape),
        }
    diff = (cpu - mps).abs()
    denom = cpu.abs().mean().clamp_min(1e-12)
    return {
        "mps_available": True,
        "mps_inference_supported": True,
        "max_abs_difference": float(diff.max()),
        "mean_abs_difference": float(diff.mean()),
        "relative_mean_difference": float(diff.mean() / denom),
        "prediction_agreement": float((cpu.argmax(1) == mps.argmax(1)).float().mean()),
        "allclose": bool(torch.allclose(cpu, mps, atol=atol, rtol=1e-3)),
    }
