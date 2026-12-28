"""Plot FID against accuracy in the research-report style."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="FID JSONL result file")
    parser.add_argument("--output", default="results/figures/fid_vs_accuracy_gaussian.png")
    parser.add_argument("--summary", default="results/metrics/fid_gaussian_summary.json")
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
    rows.sort(key=lambda row: row["noise_level"])
    fid = np.array([row["fid"] for row in rows], dtype=float)
    accuracy = np.array([row["accuracy"] for row in rows], dtype=float)
    levels = np.array([row["noise_level"] for row in rows], dtype=float)
    calibration = np.arange(len(rows)) % 2 == 0
    evaluation = ~calibration

    model = LinearRegression().fit(fid[calibration, None], accuracy[calibration])
    predicted = model.predict(fid[evaluation, None])
    mae = float(mean_absolute_error(accuracy[evaluation], predicted))
    rmse = float(mean_squared_error(accuracy[evaluation], predicted) ** 0.5)
    r2 = float(r2_score(accuracy[evaluation], predicted))
    correlation = float(np.corrcoef(fid, accuracy)[0, 1])
    summary = {
        "noise_type": "gaussian",
        "n_points": len(rows),
        "calibration_points": int(calibration.sum()),
        "evaluation_points": int(evaluation.sum()),
        "held_out_mae": mae,
        "held_out_rmse": rmse,
        "held_out_r2": r2,
        "pearson_correlation": correlation,
        "calibration_intercept": float(model.intercept_),
        "calibration_slope": float(model.coef_[0]),
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(8.4, 5.4), dpi=180)
    ax.scatter(fid, accuracy, s=58, alpha=0.82, label="Gaussian-noise data", color="#3978ad", zorder=3)
    x_line = np.linspace(fid.min(), fid.max(), 200)
    ax.plot(x_line, model.predict(x_line[:, None]), color="#3978ad", linewidth=2, linestyle="--",
            label="FID regression (degree 1)")
    ax.set_title("FID vs Accuracy Regression", pad=12, fontsize=14)
    ax.set_xlabel("FID")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.22)
    ax.legend(frameon=False, loc="upper right")
    equation = f"accuracy = {model.intercept_:.3f} {model.coef_[0]:+.5f} × FID"
    ax.text(0.03, 0.05,
            f"{equation}\nheld-out MAE = {mae * 100:.2f}%\nheld-out R² = {r2:.3f}",
            transform=ax.transAxes, fontsize=9.5, family="monospace",
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#cbd5e1"})
    fig.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    print(output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
