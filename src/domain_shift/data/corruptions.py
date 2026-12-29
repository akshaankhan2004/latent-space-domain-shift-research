"""Corruptions applied to image batches.

``add_noise`` uses the same four formulas as the original notebooks and works on
normalized images. ``corrupt_faces`` provides realistic corruptions for UTKFace,
which has no public corrupted version; it uses the severity settings published
with ImageNet-C (Hendrycks & Dietterich, 2019) and works on images in [0, 1].
"""

from __future__ import annotations

import io

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image

ARTIFICIAL_NOISES = ("gaussian", "uniform", "salt_and_pepper", "speckle")
FACE_CORRUPTIONS = {
    "brightness": (0.1, 0.2, 0.3, 0.4, 0.5),
    "contrast": (0.4, 0.3, 0.2, 0.1, 0.05),
    "gaussian_blur": (1, 2, 3, 4, 6),
    "jpeg_compression": (25, 18, 15, 10, 7),
    "pixelate": (0.6, 0.5, 0.4, 0.3, 0.25),
}


def add_noise(images: torch.Tensor, kind: str, level: float, generator: torch.Generator) -> torch.Tensor:
    """Add one of the four artificial noises at an intensity between 0 and 1."""
    def draw(function):
        return function(images.shape, generator=generator, device=images.device, dtype=images.dtype)

    if kind == "gaussian":
        return images + draw(torch.randn) * level
    if kind == "uniform":
        return images + (draw(torch.rand) - 0.5) * 2 * level
    if kind == "speckle":
        return images + images * draw(torch.randn) * level
    if kind == "salt_and_pepper":
        chance = draw(torch.rand)
        noisy = images.clone()
        noisy[chance < level / 2] = 1.0
        noisy[(chance >= level / 2) & (chance < level)] = 0.0
        return noisy
    raise ValueError(f"Unsupported noise type: {kind}")


def _blur(images: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = int(4 * sigma + 0.5)
    grid = torch.arange(-radius, radius + 1, device=images.device, dtype=images.dtype)
    kernel = torch.exp(-(grid**2) / (2 * sigma**2))
    kernel = (kernel / kernel.sum()).repeat(3, 1)
    images = functional.pad(images, (radius,) * 4, mode="replicate")
    images = functional.conv2d(images, kernel[:, None, None, :], groups=3)
    return functional.conv2d(images, kernel[:, None, :, None], groups=3)


def _jpeg(images: torch.Tensor, quality: int) -> torch.Tensor:
    arrays = (images * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    decoded = []
    for array in arrays:
        buffer = io.BytesIO()
        Image.fromarray(array).save(buffer, "JPEG", quality=quality)
        decoded.append(np.asarray(Image.open(buffer)))
    return torch.from_numpy(np.stack(decoded)).permute(0, 3, 1, 2).to(images.device, images.dtype) / 255


def corrupt_faces(images: torch.Tensor, kind: str, severity: int) -> torch.Tensor:
    """Apply a realistic corruption at severity 1 to 5 to images in [0, 1]."""
    value = FACE_CORRUPTIONS[kind][severity - 1]
    if kind == "brightness":
        peak = images.amax(1, keepdim=True)
        return (images * ((peak + value).clamp(max=1) / peak.clamp(min=1e-3))).clamp(0, 1)
    if kind == "contrast":
        mean = images.mean((2, 3), keepdim=True)
        return ((images - mean) * value + mean).clamp(0, 1)
    if kind == "gaussian_blur":
        return _blur(images, value).clamp(0, 1)
    if kind == "jpeg_compression":
        return _jpeg(images, value)
    size = images.shape[-1]
    small = functional.interpolate(images, size=int(size * value), mode="area")
    return functional.interpolate(small, size=size, mode="nearest")
