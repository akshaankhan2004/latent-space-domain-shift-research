"""Run checkpoint-backed classification domain-shift evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10

from domain_shift.data.cifar import CIFAR10CDataset, CIFAR10_MEAN, CIFAR10_STD, make_noisy_loaders
from domain_shift.evaluation.results import ResultWriter
from domain_shift.features.extract import evaluate_classifier, extract_features
from domain_shift.metrics import compute_distribution_stats, compute_fid, compute_mmd, compute_wasserstein_distance
from domain_shift.models import FeatureExtractor, load_checkpoint
from domain_shift.utils import choose_device, seed_everything


def run(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = choose_device(args.device)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
    clean = CIFAR10(args.data_root, train=False, transform=transform, download=True)
    clean_loader = DataLoader(clean, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    model = load_checkpoint(args.model, args.checkpoint, args.device)
    extractor = FeatureExtractor(model).to(device).eval()
    source_features, _ = extract_features(extractor, clean_loader, device)
    source_mean, source_cov = compute_distribution_stats(source_features)
    writer = ResultWriter(args.output_dir, args.result_stem)

    def evaluate_domain(name: str, dataset) -> None:
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        accuracy, _, _ = evaluate_classifier(model, loader, device)
        features, _ = extract_features(extractor, loader, device)
        mean, covariance = compute_distribution_stats(features)
        writer.append({
            "domain": name,
            "model": args.model,
            "checkpoint": str(args.checkpoint),
            "seed": args.seed,
            "accuracy": accuracy,
            "fid": compute_fid(source_mean, source_cov, mean, covariance),
            "mmd": compute_mmd(source_features, features),
            "wasserstein": compute_wasserstein_distance(source_mean, source_cov, mean, covariance),
            "n_samples": len(dataset),
        })

    if not args.skip_clean:
        evaluate_domain("cifar10_test", clean)
    if args.artificial_noise:
        levels = np.linspace(0, 1, args.noise_points)
        noisy_loaders = make_noisy_loaders(
            clean,
            ["gaussian", "uniform", "salt_and_pepper", "speckle"],
            levels,
            n_images=args.noise_images,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        for noise_type, level_loaders in noisy_loaders.items():
            for level, loader in level_loaders:
                accuracy, _, _ = evaluate_classifier(model, loader, device)
                features, _ = extract_features(extractor, loader, device)
                mean, covariance = compute_distribution_stats(features)
                writer.append({
                    "domain": f"{noise_type}_{level:.3f}",
                    "noise_type": noise_type,
                    "noise_level": level,
                    "model": args.model,
                    "checkpoint": str(args.checkpoint),
                    "seed": args.seed,
                    "accuracy": accuracy,
                    "fid": compute_fid(source_mean, source_cov, mean, covariance),
                    "mmd": compute_mmd(source_features, features),
                    "wasserstein": compute_wasserstein_distance(source_mean, source_cov, mean, covariance),
                    "n_samples": len(loader.dataset),
                })
    if args.corruption:
        corrupted = CIFAR10CDataset(args.cifar10c_root, args.corruption, args.severity, transform=transform, download=args.download_cifar10c)
        evaluate_domain(f"cifar10c_{args.corruption}_{args.severity}", corrupted)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/cifar10")
    parser.add_argument("--cifar10c-root", default="data/cifar10-c")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", default="resnet18", choices=["resnet18", "resnet10", "cnn", "ann"])
    parser.add_argument("--corruption")
    parser.add_argument("--severity", type=int, default=1)
    parser.add_argument("--download-cifar10c", action="store_true")
    parser.add_argument("--output-dir", default="results/metrics")
    parser.add_argument("--result-stem", default="classification")
    parser.add_argument("--artificial-noise", action="store_true")
    parser.add_argument("--noise-points", type=int, default=5)
    parser.add_argument("--noise-images", type=int, default=500)
    parser.add_argument("--skip-clean", action="store_true", help="Skip writing the clean baseline; useful when it is already recorded.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
