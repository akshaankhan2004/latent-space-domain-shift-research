"""Regression architectures used by the UTKFace experiments."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class AgeRegressor(nn.Module):
    """The ResNet18-like age regressor from the original notebook."""

    def __init__(self) -> None:
        super().__init__()
        base_model = models.resnet18(weights=None)
        self.features = nn.Sequential(*list(base_model.children())[:-2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU())
        self.regressor = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        features = self.classifier(x)
        return self.regressor(features), features


class AgeRegressor10Like(nn.Module):
    """The lightweight ResNet10-like regressor from the supplied notebook."""

    def __init__(self) -> None:
        super().__init__()
        base_model = models.resnet18(weights=None)
        self.features = nn.Sequential(*list(base_model.children())[:4])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(nn.Linear(64, 32), nn.ReLU())
        self.regressor = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        features = self.classifier(x)
        return self.regressor(features), features
