"""Small explicit PyTorch training loop for EEGNet."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .device import select_device
from .reproducibility import set_global_seed


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 15
    seed: int = 42
    prefer_mps: bool = True


def _loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    # Current Braindecode EEGNet accepts (batch, channels, times).
    features = torch.as_tensor(X, dtype=torch.float32)
    labels = torch.as_tensor(y, dtype=torch.long)
    return DataLoader(TensorDataset(features, labels), batch_size=batch_size, shuffle=shuffle)


def train_eegnet(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: TrainingConfig,
    log_path: str | Path | None = None,
) -> dict:
    if config.epochs < 1 or config.batch_size < 1 or config.patience < 1:
        raise ValueError("epochs, batch_size and patience must be positive")
    if X_train.ndim != 3 or X_val.ndim != 3 or X_train.shape[1:] != X_val.shape[1:]:
        raise ValueError("Expected train/validation arrays shaped (trials, channels, samples)")
    set_global_seed(config.seed)
    device = select_device(config.prefer_mps)
    model = model.to(device).float()
    train_loader = _loader(X_train, y_train, config.batch_size, True)
    val_loader = _loader(X_val, y_val, config.batch_size, False)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    best_loss, best_state, stale, history = float("inf"), None, 0, []
    started = time.perf_counter()
    for epoch in range(config.epochs):
        model.train()
        train_loss = 0.0
        train_n = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach()) * len(yb)
            train_n += len(yb)
        model.eval()
        val_loss = 0.0
        val_n = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                loss = criterion(model(xb), yb)
                val_loss += float(loss) * len(yb)
                val_n += len(yb)
        train_loss /= max(train_n, 1)
        val_loss /= max(val_n, 1)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "validation_loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_state, stale = (
                val_loss,
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                0,
            )
        else:
            stale += 1
            if stale >= config.patience:
                break
    if best_state is None:
        raise RuntimeError("Training produced no valid checkpoint")
    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - started
    if log_path is not None:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite training log: {path}")
        pd.DataFrame(history).to_csv(path, index=False)
    return {
        "model": model,
        "history": history,
        "best_validation_loss": best_loss,
        "epochs_trained": len(history),
        "training_seconds": elapsed,
        "device": str(device),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }


def predict_eegnet(model: nn.Module, X: np.ndarray, prefer_mps: bool = True) -> np.ndarray:
    device = select_device(prefer_mps)
    model.to(device).eval()
    loader = _loader(X, np.zeros(len(X), dtype=np.int64), 256, False)
    outputs = []
    with torch.no_grad():
        for xb, _ in loader:
            outputs.append(model(xb.to(device)).argmax(1).cpu().numpy())
    return np.concatenate(outputs) if outputs else np.array([], dtype=int)
