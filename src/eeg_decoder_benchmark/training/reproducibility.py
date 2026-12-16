"""Centralized random-state and run provenance helpers."""

from __future__ import annotations

import hashlib
import json
import platform
import random
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def environment_metadata() -> dict:
    """Collect runtime versions and hardware identifiers without assuming optional packages."""
    result = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    for package in (
        "moabb",
        "mne",
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "pyriemann",
        "torch",
        "braindecode",
    ):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "not installed"
    try:
        from .device import environment_report

        result["device_report"] = environment_report()
    except ImportError:
        result["device_report"] = {"selected_device": "not available"}
    return result


def write_run_manifest(path: str | Path, config: dict, metadata: dict) -> str:
    payload = {"config": config, "metadata": metadata}
    encoded = json.dumps(payload, sort_keys=True, default=str).encode()
    run_id = hashlib.sha256(encoded).hexdigest()[:16]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target = target.with_name(f"{target.stem}_{run_id}{target.suffix}")
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite run manifest: {target}")
    target.write_text(json.dumps({"run_id": run_id, **payload}, indent=2, default=str))
    return run_id
