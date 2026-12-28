"""Create simple actual-versus-FID-predicted plots for archived experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", default="results/experiments/classification_artificial_noise.jsonl", nargs="?")
    parser.add_argument("--summary", default="results/metrics/fid_gaussian_summary.json")
    parser.add_argument("--regression-input", help="Optional regression JSONL with error and fid fields")
    parser.add_argument("--output-dir", default="results/experiments/figures")
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
    summary = json.loads(Path(args.summary).read_text())
    slope = float(summary["calibration_slope"])
    intercept = float(summary["calibration_intercept"])
    output_root = Path(args.output_dir)

    for noise_type in sorted({row["noise_type"] for row in rows}):
        noise_rows = sorted((row for row in rows if row["noise_type"] == noise_type), key=lambda row: row["noise_level"])
        levels = np.array([row["noise_level"] for row in noise_rows], dtype=float)
        actual_accuracy = np.array([row["accuracy"] for row in noise_rows], dtype=float)
        fid = np.array([row["fid"] for row in noise_rows], dtype=float)
        predicted_accuracy = np.clip(intercept + slope * fid, 0.0, 1.0)

        noise_dir = output_root / noise_type
        noise_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=180)
        ax.plot(levels, actual_accuracy, marker="o", linewidth=2, label="Actual accuracy")
        ax.plot(levels, predicted_accuracy, marker="o", linewidth=2, linestyle="--", label="FID-predicted accuracy")
        ax.set_title(f"{noise_type}: classification accuracy")
        ax.set_xlabel("Noise level")
        ax.set_ylabel("Accuracy")
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_ylim(0, 1.02)
        ax.grid(True, alpha=0.22)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(noise_dir / "accuracy.png", bbox_inches="tight")
        plt.close(fig)
        print(noise_dir)

    if args.regression_input:
        regression_rows = [json.loads(line) for line in Path(args.regression_input).read_text().splitlines() if line.strip()]
        for noise_type in sorted({row["noise_type"] for row in regression_rows}):
            noise_rows = sorted((row for row in regression_rows if row["noise_type"] == noise_type), key=lambda row: row["noise_level"])
            levels = np.array([row["noise_level"] for row in noise_rows], dtype=float)
            actual_error = np.array([row["error"] for row in noise_rows], dtype=float)
            fid = np.array([row["fid"] for row in noise_rows], dtype=float)
            predicted_error = np.maximum(intercept + slope * fid, 0.0)
            noise_dir = output_root / noise_type
            noise_dir.mkdir(parents=True, exist_ok=True)
            fig, ax = plt.subplots(figsize=(7, 4.5), dpi=180)
            ax.plot(levels, actual_error, marker="o", linewidth=2, label="Actual error")
            ax.plot(levels, predicted_error, marker="o", linewidth=2, linestyle="--", label="FID-predicted error")
            ax.set_title(f"{noise_type}: regression error")
            ax.set_xlabel("Noise level")
            ax.set_ylabel("Error")
            ax.set_xlim(0, 1)
            ax.set_xticks(np.linspace(0, 1, 6))
            ax.grid(True, alpha=0.22)
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(noise_dir / "error.png", bbox_inches="tight")
            plt.close(fig)


if __name__ == "__main__":
    main()
