"""Create simple regression-error plots from the completed research notebook output."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression


def read_notebook_results(path: Path) -> list[dict[str, float | str]]:
    notebook = json.loads(path.read_text())
    pattern = re.compile(r"^FID:\s*([0-9.eE+-]+).*MSE:\s*([0-9.eE+-]+)\s+(.+)$")
    rows = []
    for cell in notebook["cells"]:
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
        raise ValueError(f"No saved FID/MSE rows found in {path}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", required=True)
    parser.add_argument("--output-dir", default="results/experiments/figures")
    args = parser.parse_args()
    rows = read_notebook_results(Path(args.notebook))
    model = LinearRegression().fit(np.array([[row["fid"]] for row in rows]), np.array([row["mse"] for row in rows]))
    output_root = Path(args.output_dir)
    for noise_type in sorted({str(row["noise_type"]) for row in rows}):
        selected = sorted((row for row in rows if row["noise_type"] == noise_type), key=lambda row: row["noise_level"])
        levels = np.array([row["noise_level"] for row in selected])
        actual = np.array([row["mse"] for row in selected])
        predicted = model.predict(np.array([[row["fid"]] for row in selected]))
        folder = output_root / noise_type
        folder.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=180)
        ax.plot(levels, actual, linewidth=2, label="Actual MSE")
        ax.plot(levels, predicted, linewidth=2, linestyle="--", label="FID-predicted MSE")
        ax.set_title(f"{noise_type}: regression error")
        ax.set_xlabel("Noise level")
        ax.set_ylabel("Mean squared error")
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.grid(True, alpha=0.22)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(folder / "error.png", bbox_inches="tight")
        plt.close(fig)
        print(folder / "error.png")
    print(f"rows={len(rows)} global_fid_fit_r2={model.score(np.array([[row['fid']] for row in rows]), np.array([row['mse'] for row in rows])):.4f}")


if __name__ == "__main__":
    main()
