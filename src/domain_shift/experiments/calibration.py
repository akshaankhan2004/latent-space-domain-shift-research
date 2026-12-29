"""How accuracy depends on FID, measured on 800 noisy subsets.

Calibration uses 4 artificial noises x 200 levels = 800 subsets of 500 CIFAR-10
test images and the relation logit(accuracy) = a + b * FID. The relation is then
applied to 95 CIFAR-10-C subsets (19 corruptions x 5 severities x 500 images).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from domain_shift.data.corruptions import ARTIFICIAL_NOISES
from domain_shift.estimation import PerformanceEstimator
from domain_shift.experiments.study import CifarData, write_csv


def run_calibration(device: torch.device, data_root: Path, weights_root: Path, output: Path, name: str = "ResNet-10") -> None:
    """Fit the curve on 800 noisy subsets and test it on 95 CIFAR-10-C subsets."""
    data = CifarData(device, data_root, weights_root)
    data.load(name)
    generator, chooser = torch.Generator(device=device).manual_seed(0), np.random.default_rng(0)
    first = slice(0, 500)
    estimator = PerformanceEstimator(data.evaluate(data.test.data[first], data.labels[first])[0])
    rows = []

    def add(family: str, kind: str, level: float, result) -> None:
        rows.append({"family": family, "corruption": kind, "level": level, "fid": estimator.fid(result[0]), "actual": float(result[1].mean())})

    for kind in ARTIFICIAL_NOISES:
        for level in np.linspace(0, 1, 200):
            chosen = chooser.choice(len(data.test), 500, replace=False)
            add("artificial", kind, float(level), data.evaluate(data.test.data[chosen], data.labels[chosen], (kind, float(level)), generator))
    fid, accuracy = (np.array([row[key] for row in rows]) for key in ("fid", "actual"))
    clipped = accuracy.clip(1e-5, 1 - 1e-5)
    slope, intercept = np.polyfit(fid, np.log(clipped / (1 - clipped)), 1)
    for kind in data.corruptions:
        for severity in range(1, 6):
            add("realistic", kind, severity, data.evaluate(data.corrupted(kind, severity, first), data.labels[first]))
    for row in rows:
        row["estimated"] = float(1 / (1 + np.exp(-(intercept + slope * row["fid"]))))

    def compare(family: str):
        actual, estimated = (np.array([row[key] for row in rows if row["family"] == family]) for key in ("actual", "estimated"))
        return actual, estimated, float(1 - np.sum((actual - estimated) ** 2) / np.sum((actual - actual.mean()) ** 2))

    fitted, unseen = compare("artificial"), compare("realistic")
    summary = {
        "model": name, "intercept": float(intercept), "slope": float(slope),
        "calibration_subsets": len(fitted[0]), "calibration_r2": fitted[2],
        "cifar10c_subsets": len(unseen[0]), "cifar10c_r2": unseen[2],
        "cifar10c_mean_absolute_error": float(np.abs(unseen[0] - unseen[1]).mean()),
        "cifar10c_relative_error": float(np.abs(unseen[0] - unseen[1]).sum() / unseen[0].sum()),
    }
    write_csv(output / "calibration/data/subsets.csv", rows)
    (output / "calibration/data/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"calibration: {name}, 800 subsets, R² {fitted[2]:.3f} | error {100 * summary['cifar10c_mean_absolute_error']:.2f} points on 95 CIFAR-10-C subsets", flush=True)
