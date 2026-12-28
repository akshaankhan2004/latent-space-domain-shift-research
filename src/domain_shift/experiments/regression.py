"""Run checkpoint-backed UTKFace regression domain-shift evaluation."""

from __future__ import annotations

import argparse

import numpy as np
import torch
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader
from torchvision import transforms

from domain_shift.data.download import download_utkface
from domain_shift.data.utkface import UTKFaceDataset
from domain_shift.data.cifar import NoisyDataset
from domain_shift.evaluation.results import ResultWriter
from domain_shift.features.extract import extract_features
from domain_shift.metrics import compute_distribution_stats, compute_fid
from domain_shift.metrics.knn import compute_average_knn_distance
from domain_shift.models import load_checkpoint
from domain_shift.utils import choose_device, seed_everything


@torch.no_grad()
def evaluate_regressor(model, loader, device):
    model.eval()
    predictions, targets, features = [], [], []
    for images, labels in loader:
        output, batch_features = model(images.to(device))
        predictions.append(output.squeeze(1).cpu().numpy())
        targets.append(labels.cpu().numpy())
        features.append(batch_features.cpu().numpy())
    return (
        mean_squared_error(np.concatenate(targets), np.concatenate(predictions)),
        np.concatenate(features),
    )


def run(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = choose_device(args.device)
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    root = download_utkface(args.data_root, args.utkface_url) if args.download else args.data_root
    dataset = UTKFaceDataset(root, transform=transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    model = load_checkpoint(args.model, args.checkpoint, args.device)
    clean_mse, clean_features = evaluate_regressor(model, loader, device)
    clean_mean, clean_cov = compute_distribution_stats(clean_features)
    writer = ResultWriter(args.output_dir, "regression")
    writer.append({"domain": "utkface_clean", "model": args.model, "checkpoint": str(args.checkpoint), "seed": args.seed, "mse": clean_mse, "n_samples": len(dataset)})
    if args.noise_type:
        noisy = NoisyDataset(dataset, args.noise_level, args.noise_type)
        noisy_loader = DataLoader(noisy, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        mse, features = evaluate_regressor(model, noisy_loader, device)
        mean, covariance = compute_distribution_stats(features)
        writer.append({
            "domain": f"utkface_{args.noise_type}_{args.noise_level}",
            "model": args.model,
            "checkpoint": str(args.checkpoint),
            "seed": args.seed,
            "mse": mse,
            "fid": compute_fid(clean_mean, clean_cov, mean, covariance),
            "average_knn_distance": compute_average_knn_distance(features, clean_features, k=args.k),
            "n_samples": len(noisy),
        })


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/utkface")
    parser.add_argument("--utkface-url")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", default="age_resnet18", choices=["age_resnet10_like", "age_resnet18"])
    parser.add_argument("--noise-type", choices=["gaussian", "uniform", "salt_and_pepper", "speckle"])
    parser.add_argument("--noise-level", type=float, default=0.0)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output-dir", default="results/metrics")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
