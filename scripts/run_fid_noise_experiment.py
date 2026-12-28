"""Run the final FID-only Gaussian-noise experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10

from domain_shift.data.cifar import CIFAR10_MEAN, CIFAR10_STD, NoisyDataset
from domain_shift.evaluation.results import ResultWriter
from domain_shift.features.extract import evaluate_classifier, extract_features
from domain_shift.metrics.distribution import compute_distribution_stats, compute_fid
from domain_shift.models import FeatureExtractor, load_checkpoint
from domain_shift.utils import choose_device, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data/cifar10")
    parser.add_argument("--output-dir", default="results/metrics")
    parser.add_argument("--result-stem", default="fid_gaussian")
    parser.add_argument("--noise-points", type=int, default=11)
    parser.add_argument("--noise-images", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = choose_device(args.device)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
    clean = CIFAR10(args.data_root, train=False, transform=transform, download=True)
    sample_size = min(args.noise_images, len(clean))
    indices = np.random.default_rng(args.seed).choice(len(clean), size=sample_size, replace=False).tolist()
    subset = Subset(clean, indices)

    model = load_checkpoint("resnet18", args.checkpoint, str(device))
    extractor = FeatureExtractor(model).to(device)
    reference_loader = DataLoader(clean, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    reference_features, _ = extract_features(extractor, reference_loader, device)
    reference_mean, reference_cov = compute_distribution_stats(reference_features)

    output_dir = Path(args.output_dir)
    for suffix in ("jsonl", "csv"):
        path = output_dir / f"{args.result_stem}.{suffix}"
        if path.exists():
            path.unlink()
    writer = ResultWriter(output_dir, args.result_stem)
    levels = np.linspace(0.0, 1.0, args.noise_points)
    for level in levels:
        noisy = NoisyDataset(subset, float(level), "gaussian")
        loader = DataLoader(noisy, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        accuracy, _, _ = evaluate_classifier(model, loader, device)
        target_features, _ = extract_features(extractor, loader, device)
        target_mean, target_cov = compute_distribution_stats(target_features)
        fid = compute_fid(reference_mean, reference_cov, target_mean, target_cov)
        writer.append({
            "domain": f"gaussian_{level:.2f}",
            "noise_type": "gaussian",
            "noise_level": float(level),
            "accuracy": float(accuracy),
            "fid": float(fid),
            "n_samples": sample_size,
            "seed": args.seed,
            "device": str(device),
        })
        print(f"level={level:.2f} accuracy={accuracy:.4f} fid={fid:.4f}")

    print(json.dumps({"device": str(device), "points": args.noise_points, "samples_per_point": sample_size}))


if __name__ == "__main__":
    main()
