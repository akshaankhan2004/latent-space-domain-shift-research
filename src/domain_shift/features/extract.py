"""Batched penultimate-layer extraction and evaluation."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def extract_features(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    """Extract features from a model or feature extractor and return labels."""
    model.eval()
    feature_batches = []
    labels = []
    for images, batch_labels in loader:
        output = model(images.to(device))
        if isinstance(output, tuple):
            output = output[-1]
        feature_batches.append(output.detach().cpu().numpy())
        labels.append(batch_labels.detach().cpu().numpy() if torch.is_tensor(batch_labels) else np.asarray(batch_labels))
    return np.concatenate(feature_batches), np.concatenate(labels)


@torch.no_grad()
def evaluate_classifier(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    """Return accuracy, predictions, and labels without modifying the model."""
    model.eval()
    correct = 0
    total = 0
    predictions = []
    labels = []
    for images, batch_labels in loader:
        logits = model(images.to(device))
        if isinstance(logits, tuple):
            logits = logits[0]
        batch_predictions = logits.argmax(dim=1).cpu()
        batch_labels = batch_labels.cpu()
        correct += int((batch_predictions == batch_labels).sum())
        total += len(batch_labels)
        predictions.append(batch_predictions.numpy())
        labels.append(batch_labels.numpy())
    return correct / total, np.concatenate(predictions), np.concatenate(labels)

