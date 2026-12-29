"""Run all latent-space performance-estimation experiments in one command.

The classification runner writes one self-contained folder per methodology:
``results/experiments/<method>/``.  Each folder contains raw JSONL/CSV rows,
per-noise-type actual-versus-predicted plots, and a summary of held-out MAE.

Regression is intentionally opt-in.  The supplied regression notebook contains
completed FID/MSE rows but not the latent feature arrays needed to recompute
the other metrics.  Pass a feature export to a future regression adapter rather
than silently reporting made-up comparisons.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10

from domain_shift.data.cifar import CIFAR10_MEAN, CIFAR10_STD, NoisyDataset
from domain_shift.features.extract import evaluate_classifier, extract_features
from domain_shift.metrics.distribution import (
    compute_distribution_stats,
    compute_fid,
    compute_mmd,
    compute_wasserstein_distance,
)
from domain_shift.metrics.geometry import compute_twonn_intrinsic_dimension
from domain_shift.metrics.topology import compute_ph_dimension
from domain_shift.models import FeatureExtractor, load_checkpoint
from domain_shift.utils import choose_device, seed_everything


METHODS = ("fid", "wasserstein", "mmd", "twonn", "phdim", "pca_spectrum")
NOISE_TYPES = ("gaussian", "uniform", "salt_and_pepper", "speckle")


def pca_spectrum_dimension(features: np.ndarray, threshold: float = 0.90) -> float:
    """Return the number of PCs required to explain ``threshold`` variance."""
    spectrum = PCA().fit(features).explained_variance_ratio_
    return float(np.searchsorted(np.cumsum(spectrum), threshold) + 1)


def metric_values(reference: np.ndarray, target: np.ndarray, geometry_points: int) -> dict[str, float]:
    """Compute all metrics using deterministic, bounded feature subsets."""
    n = min(geometry_points, len(reference), len(target))
    ref_small = reference[:n]
    target_small = target[:n]
    # All comparison metrics use the same bounded paired subset.  The final
    # headline FID experiment remains separate and uses its committed protocol.
    ref_mu, ref_cov = compute_distribution_stats(ref_small)
    target_mu, target_cov = compute_distribution_stats(target_small)
    try:
        phdim = compute_ph_dimension(target_small, n_min=10, delta=5, alpha=1.0, seed=0)
    except ValueError:
        # A degenerate low-noise sample can have no valid PH0 energy range.
        # Keep the row explicit and let the summary omit that failed point.
        phdim = float("nan")
    return {
        "fid": compute_fid(ref_mu, ref_cov, target_mu, target_cov),
        "wasserstein": compute_wasserstein_distance(ref_mu, ref_cov, target_mu, target_cov),
        "mmd": compute_mmd(ref_small, target_small, gamma=1.0),
        "twonn": compute_twonn_intrinsic_dimension(target_small, num_samples=4),
        "phdim": phdim,
        "pca_spectrum": pca_spectrum_dimension(target_small),
    }


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    fields = list(rows[0])
    with path.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fit_and_plot(method: str, rows: list[dict], output_root: Path) -> dict[str, float]:
    """Fit alternating levels and write one actual/predicted plot per noise type."""
    method_root = output_root / method
    errors: dict[str, float] = {}
    for noise_type in NOISE_TYPES:
        selected = sorted((r for r in rows if r["noise_type"] == noise_type), key=lambda r: r["noise_level"])
        selected = [r for r in selected if np.isfinite(float(r[method]))]
        x = np.asarray([[r[method]] for r in selected], dtype=float)
        y = np.asarray([r["accuracy"] for r in selected], dtype=float)
        if len(selected) < 4:
            errors[noise_type] = float("nan")
            continue
        calibration = np.arange(len(selected)) % 2 == 0
        model = LinearRegression().fit(x[calibration], y[calibration])
        prediction = np.clip(model.predict(x), 0.0, 1.0)
        errors[noise_type] = float(mean_absolute_error(y[~calibration], prediction[~calibration]) * 100)

        folder = method_root / "figures" / noise_type
        folder.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=180)
        levels = np.asarray([r["noise_level"] for r in selected])
        ax.plot(levels, y, marker="o", linewidth=2, label="Actual accuracy")
        ax.plot(levels, prediction, marker="o", linestyle="--", linewidth=2, label=f"{method} predicted accuracy")
        label = "FID" if method == "fid" else method
        ax.set_title(f"{label}: {noise_type} classification accuracy")
        ax.set_xlabel("Noise level")
        ax.set_ylabel("Accuracy")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.grid(True, alpha=0.22)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(folder / "accuracy.png", bbox_inches="tight")
        plt.close(fig)

    (method_root / "summary.json").write_text(json.dumps({"held_out_mae_percentage": errors}, indent=2) + "\n")
    return errors


def load_regression_notebook(path: Path) -> list[dict]:
    """Extract completed FID/MSE rows from the supplied regression notebook."""
    notebook = json.loads(path.read_text())
    pattern = re.compile(r"^FID:\s*([0-9.eE+-]+).*MSE:\s*([0-9.eE+-]+)\s+(.+)$")
    rows = []
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            if output.get("output_type") != "stream":
                continue
            for line in "".join(output.get("text", [])).splitlines():
                match = pattern.match(line)
                if match:
                    domain = match.group(3).strip()
                    noise_type, level = domain.rsplit("_", 1)
                    rows.append({"noise_type": noise_type, "noise_level": float(level), "fid": float(match.group(1)), "mse": float(match.group(2))})
    if not rows:
        raise ValueError(f"No FID/MSE rows found in {path}")
    return rows


def write_regression_results(notebook_path: Path, output_root: Path) -> float:
    rows = load_regression_notebook(notebook_path)
    x = np.asarray([[row["fid"]] for row in rows])
    y = np.asarray([row["mse"] for row in rows])
    model = LinearRegression().fit(x, y)
    predicted = model.predict(x)
    intercept = float(model.intercept_)
    slope = float(model.coef_[0])
    mae = float(mean_absolute_error(y, predicted))
    write_rows(output_root / "fid" / "regression", [{**row, "predicted_mse": float(pred)} for row, pred in zip(rows, predicted)])
    (output_root / "fid" / "regression_summary.json").write_text(json.dumps({"n_points": len(rows), "mse_mae": mae, "r2": float(r2_score(y, predicted))}, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=180)
    ax.scatter(y, predicted, s=18, alpha=0.55, color="#3978ad")
    limits = [float(min(y.min(), predicted.min())), float(max(y.max(), predicted.max()))]
    ax.plot(limits, limits, "--", color="#111827", label="Perfect prediction")
    ax.set_title("FID prediction of regression MSE")
    ax.set_xlabel("Actual MSE")
    ax.set_ylabel("FID-predicted MSE")
    ax.legend(frameon=False)
    ax.text(0.04, 0.96, f"MAE = {mae:.2f}\nR² = {r2_score(y, predicted):.3f}", transform=ax.transAxes, va="top", family="monospace")
    fig.tight_layout()
    (output_root / "fid").mkdir(parents=True, exist_ok=True)
    fig.savefig(output_root / "fid" / "regression.png", bbox_inches="tight")
    plt.close(fig)

    for noise_type in sorted({row["noise_type"] for row in rows}):
        selected = sorted((row for row in rows if row["noise_type"] == noise_type), key=lambda row: row["noise_level"])
        levels = [row["noise_level"] for row in selected]
        actual = [row["mse"] for row in selected]
        fitted = [intercept + slope * row["fid"] for row in selected]
        folder = output_root / "fid" / "figures" / noise_type
        folder.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=180)
        ax.plot(levels, actual, linewidth=2, label="Actual MSE")
        ax.plot(levels, fitted, linestyle="--", linewidth=2, label="FID-predicted MSE")
        ax.set_title(f"FID: {noise_type} regression error")
        ax.set_xlabel("Noise level")
        ax.set_ylabel("Mean squared error")
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.grid(True, alpha=0.22)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(folder / "error.png", bbox_inches="tight")
        plt.close(fig)
    return mae


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data/cifar10")
    parser.add_argument("--output-dir", default="results/experiments")
    parser.add_argument("--noise-points", type=int, default=11)
    parser.add_argument("--noise-images", type=int, default=500)
    parser.add_argument("--geometry-images", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--regression-notebook", help="Optional completed regression notebook containing FID/MSE rows")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = choose_device(args.device)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
    clean = CIFAR10(args.data_root, train=False, transform=transform, download=True)
    indices = np.random.default_rng(args.seed).choice(len(clean), size=min(args.noise_images, len(clean)), replace=False).tolist()
    subset = Subset(clean, indices)
    model = load_checkpoint("resnet18", args.checkpoint, str(device))
    extractor = FeatureExtractor(model).to(device)
    # Use the same fixed reference subset for every method and every noise type.
    # This keeps the comparison paired and avoids an unnecessary 10,000-image
    # feature extraction before the actual 11-level experiment begins.
    ref_loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    reference, _ = extract_features(extractor, ref_loader, device)

    rows = {method: [] for method in METHODS}
    for noise_type in NOISE_TYPES:
        for level in np.linspace(0.0, 1.0, args.noise_points):
            loader = DataLoader(NoisyDataset(subset, float(level), noise_type), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
            accuracy, _, _ = evaluate_classifier(model, loader, device)
            target, _ = extract_features(extractor, loader, device)
            values = metric_values(reference, target, args.geometry_images)
            base = {"noise_type": noise_type, "noise_level": float(level), "accuracy": float(accuracy), "n_samples": len(subset), "seed": args.seed}
            for method in METHODS:
                rows[method].append({**base, method: float(values[method])})
            print(f"{noise_type} level={level:.2f} accuracy={accuracy:.4f}")

    output_root = Path(args.output_dir)
    regression_mae = write_regression_results(Path(args.regression_notebook), output_root) if args.regression_notebook else None
    comparison = []
    for method in METHODS:
        write_rows(output_root / method / "classification", rows[method])
        print(f"saved {method} classification rows", flush=True)
        errors = fit_and_plot(method, rows[method], output_root)
        comparison.append({"method": method, **{f"classification_{k}_mae_pct": v for k, v in errors.items()}})

    write_rows(output_root / "comparison", comparison)
    (output_root / "comparison.md").write_text(render_comparison(comparison))


def render_comparison(rows: list[dict]) -> str:
    columns = ["method", "classification_gaussian_mae_pct", "classification_uniform_mae_pct", "classification_salt_and_pepper_mae_pct", "classification_speckle_mae_pct"]
    lines = ["| Method | Gaussian classification MAE (%) | Uniform classification MAE (%) | Salt-and-pepper classification MAE (%) | Speckle classification MAE (%) |", "|---|---:|---:|---:|---:|"]
    for row in rows:
        values = [row[c] if isinstance(row[c], str) else f"{row[c]:.2f}" for c in columns]
        lines.append("| " + " | ".join(values) + " |")
    lines.append("\nClassification MAE is held out on alternating noise levels. Regression results are shown separately in the FID experiment folder.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
