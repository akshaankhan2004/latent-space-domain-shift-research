"""FastAPI adapter around the existing research package.

This module deliberately contains orchestration and serialization only. Model
architectures, preprocessing, corruptions, feature extraction, and metrics are
imported from ``domain_shift`` rather than reimplemented for the web UI.
"""

from __future__ import annotations

import base64
import io
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10

from domain_shift.data.cifar import CIFAR10CDataset, CIFAR10_MEAN, CIFAR10_STD, NoisyDataset
from domain_shift.features.extract import evaluate_classifier
from domain_shift.metrics import compute_fid, compute_mmd, compute_distribution_stats, compute_wasserstein_distance
from domain_shift.models import FeatureExtractor, load_checkpoint
from domain_shift.utils import choose_device


APP_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = Path(os.getenv("DOMAIN_SHIFT_DATA_ROOT", APP_ROOT / "data" / "cifar10"))
CIFAR10C_ROOT = Path(os.getenv("DOMAIN_SHIFT_CIFAR10C_ROOT", APP_ROOT / "data" / "cifar10-c"))
CHECKPOINT = os.getenv(
    "DOMAIN_SHIFT_CHECKPOINT",
    str(APP_ROOT / "original_source" / "Research-Akshaan" / "Classification" / "weights" / "Resnet18_CIFAR10_88.88%.pth"),
)
CHECKPOINT_URL = os.getenv("DOMAIN_SHIFT_CHECKPOINT_URL", "")

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
SUPPORTED_CORRUPTIONS = ["clean", "gaussian", "uniform", "salt_and_pepper", "speckle"]

app = FastAPI(title="Domain Shift Research Lab API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class PredictRequest(BaseModel):
    image_index: int = Field(default=0, ge=0, le=9999)
    corruption: str = Field(default="clean")
    severity: float = Field(default=0.0, ge=0.0, le=1.0)
    model: str = Field(default="resnet18")
    checkpoint: str | None = None
    device: str = Field(default="auto")


def _transform():
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)])


@lru_cache(maxsize=4)
def _load_model(model_name: str, checkpoint: str, device_name: str):
    device = choose_device(device_name)
    model = load_checkpoint(model_name, checkpoint, device_name)
    return model, FeatureExtractor(model).to(device).eval(), device


def _png_base64(array: np.ndarray) -> str:
    image = Image.fromarray(np.asarray(array, dtype=np.uint8), mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _display_image(tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    image = (tensor.detach().cpu() * std + mean).clamp(0, 1)
    return (image.permute(1, 2, 0).numpy() * 255).round()


def _sample(index: int, corruption: str, severity: float):
    raw_dataset = CIFAR10(DATA_ROOT, train=False, download=True)
    clean_dataset = CIFAR10(DATA_ROOT, train=False, transform=_transform(), download=False)
    index = min(index, len(clean_dataset) - 1)
    clean_tensor, label = clean_dataset[index]
    original = np.asarray(raw_dataset.data[index])
    if corruption == "clean" or severity == 0:
        return clean_tensor, original, label
    if corruption in {"gaussian", "uniform", "salt_and_pepper", "speckle"}:
        shifted_tensor, _ = NoisyDataset(clean_dataset, severity, corruption)[index]
        return shifted_tensor, original, label
    if corruption not in SUPPORTED_CORRUPTIONS:
        raise HTTPException(400, f"Unsupported corruption: {corruption}")
    raise HTTPException(400, "CIFAR-10-C is not bundled; mount data/cifar10-c and use its corruption arrays in a batch experiment.")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "device": str(choose_device("auto"))}


@app.get("/api/models")
def models() -> list[dict[str, Any]]:
    return [{
        "id": "resnet18",
        "label": "ResNet-18 / CIFAR-10",
        "checkpoint": CHECKPOINT,
        "checkpoint_url": CHECKPOINT_URL,
        "available": Path(CHECKPOINT).exists(),
    }]


@app.get("/api/datasets")
def datasets() -> list[dict[str, Any]]:
    return [
        {"id": "cifar10", "label": "CIFAR-10 test split", "available": DATA_ROOT.exists()},
        {"id": "cifar10c", "label": "CIFAR-10-C", "available": CIFAR10C_ROOT.exists()},
    ]


@app.get("/api/metrics")
def metrics() -> list[dict[str, str]]:
    return [
        {"id": "fid", "label": "FID", "kind": "distributional"},
        {"id": "mmd", "label": "MMD", "kind": "distributional"},
        {"id": "wasserstein", "label": "Wasserstein distance", "kind": "distributional"},
        {"id": "magnitude_dimension", "label": "Magnitude Dimension", "kind": "geometric"},
        {"id": "knn", "label": "Average KNN distance", "kind": "geometric"},
    ]


@app.get("/api/results/classification")
def classification_results() -> list[dict[str, Any]]:
    import json

    rows: list[dict[str, Any]] = []
    for filename in ("classification.jsonl", "classification_artificial_noise.jsonl"):
        path = APP_ROOT / "results" / "metrics" / filename
        if path.exists():
            rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return rows


@app.post("/api/predict")
def predict(request: PredictRequest) -> dict[str, Any]:
    if request.model != "resnet18":
        raise HTTPException(400, "Only the supplied ResNet-18 checkpoint is registered in this first platform slice.")
    checkpoint = request.checkpoint or CHECKPOINT
    if not Path(checkpoint).exists():
        raise HTTPException(400, "Checkpoint is unavailable. Download the linked checkpoint and set DOMAIN_SHIFT_CHECKPOINT.")
    shifted, original, label = _sample(request.image_index, request.corruption, request.severity)
    model, _, device = _load_model(request.model, checkpoint, request.device)
    with torch.no_grad():
        logits = model(shifted.unsqueeze(0).to(device))
        if isinstance(logits, tuple):
            logits = logits[0]
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
    predicted = int(probabilities.argmax())
    return {
        "image_index": request.image_index,
        "label": int(label),
        "label_name": CLASS_NAMES[int(label)],
        "prediction": predicted,
        "prediction_name": CLASS_NAMES[predicted],
        "confidence": float(probabilities[predicted]),
        "probabilities": [{"class": name, "probability": float(probabilities[i])} for i, name in enumerate(CLASS_NAMES)],
        "correct": predicted == int(label),
        "device": str(device),
        "original_image": _png_base64(original),
        "shifted_image": _png_base64(_display_image(shifted)),
    }


@app.get("/api/summary")
def summary() -> dict[str, Any]:
    results = classification_results()
    clean = next((row for row in results if row.get("domain") == "cifar10_test"), None)
    return {"clean_baseline": clean, "noise_points": len([row for row in results if row.get("noise_type")])}
