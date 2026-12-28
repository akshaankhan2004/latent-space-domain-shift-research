"""Original CIFAR-10 classifier architectures.

These definitions intentionally preserve layer names and forward behavior used
by the supplied checkpoints. In particular, the artificial-noise notebook
normalizes the outputs of ``ResNet10``, ``CNNClassifier``, and ``ANNClassifier``;
that behavior is retained here.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as functional


class BasicBlock(nn.Module):
    """Residual block used by the original CIFAR models."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return self.relu(out)


class _CifarResNet(nn.Module):
    """Shared construction for the original ResNet10 and ResNet18 variants."""

    blocks_per_layer: int

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, self.blocks_per_layer, stride=1)
        self.layer2 = self._make_layer(128, self.blocks_per_layer, stride=2)
        self.layer3 = self._make_layer(256, self.blocks_per_layer, stride=2)
        self.layer4 = self._make_layer(512, self.blocks_per_layer, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, out_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for block_stride in strides:
            layers.append(BasicBlock(self.in_channels, out_channels, block_stride))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.maxpool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        return self.fc(out)


class ResNet18(_CifarResNet):
    """The custom CIFAR-10 ResNet18 used by the main notebook."""

    blocks_per_layer = 2


class ResNet10(_CifarResNet):
    """The one-block-per-layer ResNet10 used in artificial-noise experiments."""

    blocks_per_layer = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return functional.normalize(super().forward(x), p=2, dim=1)


class CNNClassifier(nn.Module):
    """The 512-dimensional CNN classifier from the artificial-noise notebook."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(256 * 4 * 4, 512), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)
        return functional.normalize(self.classifier(features), p=2, dim=1)


class ANNClassifier(nn.Module):
    """The fully-connected 512-dimensional classifier from the source notebook."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Flatten(), nn.Linear(3 * 32 * 32, 1024), nn.ReLU(inplace=True),
            nn.Linear(1024, 512), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)
        return functional.normalize(self.classifier(features), p=2, dim=1)


class FeatureExtractor(nn.Module):
    """Remove the final child module and flatten its output, as in the notebooks."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.features = nn.Sequential(*list(model.children())[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return x.view(x.size(0), -1)

