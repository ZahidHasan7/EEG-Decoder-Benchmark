"""Braindecode EEGNet factory with version-tolerant constructor validation."""

from __future__ import annotations

import inspect


def build_eegnet(n_channels: int, n_classes: int, n_times: int, **overrides):
    """Instantiate Braindecode EEGNetv4 using the installed API.

    Raises an actionable error when the installed Braindecode API is incompatible.
    """
    try:
        from braindecode.models import EEGNet
    except ImportError:
        try:
            from braindecode.models import EEGNetv4 as EEGNet
        except ImportError as exc:
            raise ImportError("Install the 'deep' extra: pip install -e '.[deep]'") from exc
    signature = inspect.signature(EEGNet)
    params = signature.parameters
    candidates = {"n_chans": n_channels, "n_outputs": n_classes, "n_times": n_times}
    candidates.update(overrides)
    unsupported = set(candidates) - set(params)
    if unsupported:
        raise RuntimeError(
            f"Installed Braindecode EEGNet API does not accept: {sorted(unsupported)}; "
            f"signature={signature}"
        )
    return EEGNet(**candidates)
