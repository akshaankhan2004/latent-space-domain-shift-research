"""Run the saved classifier on a dense, FID-only noise sweep."""

from __future__ import annotations

import argparse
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
    parser.add_argument("--output-dir", default="results/experiments")
    parser.add_argument("--result-stem", default="classification_noise_dense")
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
    indices = np.random.default_rng(args.seed).choice(len(clean), size=min(args.noise_images, len(clean)), replace=False).tolist()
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
    for noise_type in ("gaussian", "uniform", "salt_and_pepper", "speckle"):
        for level in np.linspace(0.0, 1.0, args.noise_points):
            loader = DataLoader(NoisyDataset(subset, float(level), noise_type), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
            accuracy, _, _ = evaluate_classifier(model, loader, device)
            features, _ = extract_features(extractor, loader, device)
            target_mean, target_cov = compute_distribution_stats(features)
            writer.append({
                "domain": f"{noise_type}_{level:.2f}",
                "noise_type": noise_type,
                "noise_level": float(level),
                "accuracy": float(accuracy),
                "fid": compute_fid(reference_mean, reference_cov, target_mean, target_cov),
                "n_samples": len(subset),
                "seed": args.seed,
            })
            print(f"{noise_type} level={level:.2f} accuracy={accuracy:.4f}")


if __name__ == "__main__":
    main()
