"""Checkpoint loading with explicit, safe handling of common formats."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch

from .classification import ANNClassifier, CNNClassifier, ResNet10, ResNet18
from .regression import AgeRegressor, AgeRegressor10Like
from ..utils.runtime import choose_device


MODEL_FACTORIES: dict[str, Callable[[], torch.nn.Module]] = {
    "resnet10": ResNet10,
    "resnet18": ResNet18,
    "cnn": CNNClassifier,
    "ann": ANNClassifier,
    "age_resnet18": AgeRegressor,
    "age_resnet10_like": AgeRegressor10Like,
}


def load_checkpoint(model_name: str, checkpoint: str | Path, device: str = "auto") -> torch.nn.Module:
    """Instantiate a known architecture and load a supplied state dictionary."""
    if model_name not in MODEL_FACTORIES:
        raise KeyError(f"Unknown model {model_name!r}; choose from {sorted(MODEL_FACTORIES)}")
    target_device = choose_device(device)
    model = MODEL_FACTORIES[model_name]().to(target_device)
    payload = torch.load(checkpoint, map_location=target_device)
    state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    if any(key.startswith("module.") for key in state_dict):
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    return model
