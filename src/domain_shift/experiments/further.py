"""Further experiments: very few images, few classes, and what the method depends on.

* class balance      - samples of 50 or 100 images that cover only 1, 2 or 5 classes
* uneven classes     - samples in which one class makes up 30%, 50% or 70% of the images
                       (both also with the dispersion score of Xie et al., 2023)
* sample size        - how FID itself reacts to the number of images
* calibration images - how many labelled images the calibration needs
* reference images   - how many training images are needed
* noise types        - how many artificial noises the calibration needs
* parts              - which parts of FID and which kind of curve matter
* dimension          - intrinsic dimension (2NN, PCA) against FID by number of images

The class balance, uneven classes and the parts of FID are tested on every classifier, the rest on ResNet-18.
All of them use subsets of images that are not used for calibration, and follow
the same rule as the main study: the corruption being tested is never calibrated on.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from domain_shift.data.corruptions import ARTIFICIAL_NOISES
from domain_shift.estimation import PerformanceEstimator
from domain_shift.experiments.study import CifarData, StudyConfig, add_predictions, arrange, cifar_pools, write_csv
from domain_shift.metrics.distribution import compute_dispersion, compute_distribution_stats, matrix_square_root
from domain_shift.metrics.geometry import compute_pca_dimension, compute_twonn
from domain_shift.utils import seed_everything

MAIN_MODEL = "ResNet-18"
CLASS_METHODS = ("fid", "matched_fid", "confidence", "dispersion", "dispersion_raw")


@dataclass
class Pool:
    """Features and predictions for one pool of images under one corruption."""

    family: str
    corruption: str
    level: float
    pool: str
    features: np.ndarray
    correct: np.ndarray
    confidence: np.ndarray
    predicted: np.ndarray
    labels: np.ndarray

    def row(self, images: int, chosen: np.ndarray | None = None, actual: float | None = None, **values) -> dict:
        """Describe one subset in the format that ``add_predictions`` expects."""
        return {"family": self.family, "corruption": self.corruption, "level": self.level, "pool": self.pool, "images": images,
                "actual": float(self.correct.mean()) if actual is None else actual,
                "subset_actual": None if chosen is None else float(self.correct[chosen].mean()), **values}


def collect(data: CifarData, config: StudyConfig) -> list[Pool]:
    """Run the classifier once on every corruption and keep the results in memory."""
    pools = []
    for condition in data.conditions(config):
        for name, part in cifar_pools(config).items():
            result = getattr(condition, name)
            if result is not None:
                features, *rest = result
                pools.append(Pool(condition.family, condition.corruption, condition.level, name, features.astype(np.float16), *rest, data.labels[part]))
    return pools


def measure(work: Callable[[tuple], dict], jobs: list[tuple]) -> list[dict]:
    """Run small linear-algebra jobs in parallel, one thread each."""
    with threadpool_limits(1), ThreadPoolExecutor() as threads:
        return list(threads.map(work, jobs))


def error(rows: list[dict], method: str, **wanted) -> float:
    """Mean absolute error in accuracy points of the rows that match ``wanted``."""
    chosen = [row for row in rows if all(row[key] == value for key, value in wanted.items())]
    return 100 * float(np.nanmean([abs(row[f"{method}_prediction"] - row["actual"]) for row in chosen]))


def by_family(rows: list[dict], method: str = "fid", **wanted) -> dict[str, float]:
    return {family: error(rows, method, family=family, **wanted) for family in ("artificial", "realistic")}


def class_measures(pool: Pool, chosen: np.ndarray, estimator: PerformanceEstimator) -> dict[str, float]:
    """Every measure that is compared on samples with few or uneven classes."""
    features, predicted = pool.features[chosen], pool.predicted[chosen]
    return {"fid": estimator.fid(features), "matched_fid": estimator.fid(features, predicted), "confidence": float(pool.confidence[chosen].mean()),
            "dispersion": compute_dispersion(features, predicted), "dispersion_raw": compute_dispersion(features, predicted, normalise=False)}


def class_balance(pools: list[Pool], estimator: PerformanceEstimator, config: StudyConfig, seed: int) -> tuple[list[dict], dict]:
    """Samples that cover only a few classes, with the usual and the class-matched FID."""
    jobs = []
    for number, pool in enumerate(pools):
        generator = np.random.default_rng([seed, number, 1])
        # The calibration never knows that the new images may cover fewer classes.
        for count in (1, 2, 5, 10) if pool.pool == "target" else (10,):
            repeats = config.balance_subsets if count < 10 else config.subsets_per_condition
            chosen_classes = [[name] for name in range(10)] if count == 1 else [generator.choice(10, count, replace=False) for _ in range(repeats)]
            for classes in chosen_classes:
                candidates = np.flatnonzero(np.isin(pool.labels, classes))
                for size in config.balance_sizes:
                    jobs.append((pool, count, size, np.sort(generator.choice(candidates, size, replace=False)), float(pool.correct[candidates].mean())))

    def work(job: tuple) -> dict:
        pool, count, size, chosen, actual = job
        return pool.row(size, chosen, actual, classes=count, **class_measures(pool, chosen, estimator))

    rows = add_predictions(measure(work, jobs), CLASS_METHODS)
    clean = float(np.mean([pool.correct.mean() for pool in pools if pool.pool == "calibration" and pool.level == 0]))
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"], row["images"], row["classes"]].append(row)
    summary = {}
    for (family, size, count), members in sorted(groups.items()):
        actual = np.array([row["actual"] for row in members])
        summary.setdefault(family, {}).setdefault(str(size), {})[str(count)] = {
            "subsets": len(members), "mean_actual": 100 * float(actual.mean()),
            **{method: error(members, method) for method in CLASS_METHODS},
            "matched_bias": 100 * float(np.mean([row["matched_fid_prediction"] - row["actual"] for row in members])),
            "dispersion_bias": 100 * float(np.mean([row["dispersion_prediction"] - row["actual"] for row in members])),
            "labelled": 100 * float(np.mean([abs(row["subset_actual"] - row["actual"]) for row in members])),
            "no_change": 100 * float(np.abs(clean - actual).mean()),
        }
    return rows, summary


def gain_interval(rows: list[dict], better: str, method: str, repeats: int = 4_000) -> list[float]:
    """How many points ``better`` saves over ``method``, with a 95% bootstrap interval over the corruption types."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["corruption"]].append(100 * (abs(row[f"{method}_prediction"] - row["actual"]) - abs(row[f"{better}_prediction"] - row["actual"])))
    gains = np.array([np.mean(values) for values in groups.values()])
    drawn = np.random.default_rng(0).choice(gains, (repeats, len(gains))).mean(1)
    return [float(gains.mean()), *map(float, np.percentile(drawn, (2.5, 97.5)))]


def uneven_classes(pools: list[Pool], estimator: PerformanceEstimator, config: StudyConfig) -> dict:
    """All classes may be present, but one of them makes up a given share of the images."""
    jobs = []
    for number, pool in enumerate(pools):
        if pool.pool == "target" and pool.family == "artificial":
            continue
        # The calibration never knows that the new images may be uneven.
        for size in config.uneven_sizes:
            for share in ("random", *config.uneven_shares) if pool.pool == "target" else ("random",):
                for repeat in range(config.uneven_subsets):
                    generator = np.random.default_rng([config.seed, number, size, repeat, 0 if share == "random" else round(100 * share)])
                    if share == "random":
                        chosen, actual = generator.choice(len(pool.labels), size, replace=False), float(pool.correct.mean())
                    else:
                        main = pool.labels == generator.integers(10)
                        count = generator.binomial(size, share)
                        chosen = np.concatenate([generator.choice(np.flatnonzero(main), count, replace=False), generator.choice(np.flatnonzero(~main), size - count, replace=False)])
                        actual = float(share * pool.correct[main].mean() + (1 - share) * pool.correct[~main].mean())
                    jobs.append((pool, size, str(share), chosen, actual))

    def work(job: tuple) -> dict:
        pool, size, share, chosen, actual = job
        return pool.row(size, chosen, actual, share=share, **class_measures(pool, chosen, estimator))

    rows = add_predictions(measure(work, jobs), CLASS_METHODS)
    groups = defaultdict(list)
    for row in rows:
        groups[row["images"], row["share"]].append(row)
    summary: dict = {}
    for (size, share), members in groups.items():
        summary.setdefault(str(size), {})[share] = {
            "subsets": len(members), **{method: error(members, method) for method in CLASS_METHODS},
            "gain": gain_interval(members, "matched_fid", "fid"), "gain_over_dispersion": gain_interval(members, "matched_fid", "dispersion"),
        }
    return summary


def one_class_example(pools: list[Pool], reference: np.ndarray, labels: np.ndarray, estimator: PerformanceEstimator, size: int) -> tuple[list[dict], dict]:
    """Clean images of one class in latent space, against all classes and against their own."""
    clean = next(pool for pool in pools if pool.pool == "target" and pool.level == 0)
    chosen = np.flatnonzero(clean.labels == 1)[:size]
    features = clean.features[chosen].astype(np.float64)
    known, new = arrange([reference[:2000], features], seed=0)
    rows = [{"group": "same class" if label == 1 else "other classes", "x": float(x), "y": float(y)} for (x, y), label in zip(known, labels)]
    rows += [{"group": "new images", "x": float(x), "y": float(y)} for x, y in new]
    everything = np.sort(np.random.default_rng(0).choice(len(clean.features), size, replace=False))
    return rows, {"fid": estimator.fid(features), "matched_fid": estimator.fid(features, clean.predicted[chosen]), "all_classes_fid": estimator.fid(clean.features[everything]),
                  "actual": 100 * float(clean.correct[clean.labels == 1].mean()), "images": size}


def sample_size(pools: list[Pool], estimator: PerformanceEstimator, config: StudyConfig) -> dict:
    """FID by number of images, and the effect of calibrating with another number."""
    sizes = config.sample_sizes
    jobs = [(pool, size, np.random.default_rng([number, size, repeat]).choice(len(pool.features), size, replace=False))
            for number, pool in enumerate(pools) for size in sizes for repeat in range(3)]
    rows = measure(lambda job: job[0].row(job[1], fid=estimator.fid(job[0].features[job[2]])), jobs)
    values = {}
    for kind, level in (("gaussian", 0.0), ("gaussian", 0.2), ("gaussian", 0.4), ("gaussian", 1.0)):
        levels = sorted({pool.level for pool in pools if pool.corruption == kind})
        nearest = min(levels, key=lambda value: abs(value - level))
        values[f"{nearest:.2f}"] = {str(size): float(np.mean([row["fid"] for row in rows if row["corruption"] == kind and row["level"] == nearest and row["images"] == size])) for size in sizes}
    same = add_predictions([dict(row) for row in rows], ("fid",))
    other = []
    for size in sizes:
        mixed = [{**row, "images": size} for row in rows if row["pool"] == "calibration" and row["images"] == max(sizes)]
        mixed += [dict(row) for row in rows if row["pool"] == "target" and row["images"] == size]
        other += add_predictions(mixed, ("fid",))
    return {"gaussian_fid": values, "error_same_size": {str(size): by_family(same, images=size) for size in sizes},
            f"error_calibrated_with_{max(sizes)}": {str(size): by_family(other, images=size) for size in sizes}}


def draw_subsets(pools: list[Pool], config: StudyConfig) -> list[tuple[Pool, np.ndarray]]:
    """The subsets shared by the remaining experiments."""
    return [(pool, np.random.default_rng([number, repeat]).choice(len(pool.features), config.subset_size, replace=False))
            for number, pool in enumerate(pools) for repeat in range(config.subsets_per_condition // 2)]


class PolynomialCurve:
    """A polynomial from FID to accuracy, optionally fitted in logit space."""

    def __init__(self, degree: int, logit: bool) -> None:
        self.degree, self.logit = degree, logit

    def __call__(self, metric, accuracy) -> "PolynomialCurve":
        metric, accuracy = np.asarray(metric), np.clip(accuracy, 1e-3, 1 - 1e-3)
        self.scale = metric.max()
        self.weights = np.polyfit(metric / self.scale, np.log(accuracy / (1 - accuracy)) if self.logit else accuracy, self.degree)
        return self

    def predict(self, metric) -> np.ndarray:
        value = np.polyval(self.weights, np.asarray(metric) / self.scale)
        return 1 / (1 + np.exp(-value)) if self.logit else value


def dependencies(pools: list[Pool], reference: np.ndarray, estimator: PerformanceEstimator, config: StudyConfig) -> dict:
    """Vary one ingredient of the method at a time."""
    subsets = draw_subsets(pools, config)
    size = config.subset_size

    def fid_rows(measured: PerformanceEstimator) -> list[dict]:
        return measure(lambda job: job[0].row(size, fid=measured.fid(job[0].features[job[1]])), subsets)

    base = fid_rows(estimator)
    result: dict = {}

    result["reference_images"] = {str(count): by_family(add_predictions(fid_rows(PerformanceEstimator(reference[:count])), ("fid",)))
                                  for count in config.reference_sizes if count < len(reference)}
    result["reference_images"][str(len(reference))] = by_family(add_predictions([dict(row) for row in base], ("fid",)))

    result["calibration_images"] = {}
    for count in config.calibration_sizes:
        jobs = [(pool, np.random.default_rng([number, count, repeat]).choice(count, size, replace=False)) for number, pool in enumerate(pools)
                if pool.pool == "calibration" for repeat in range(config.subsets_per_condition // 2)]
        known = measure(lambda job: job[0].row(size, actual=float(job[0].correct[:count].mean()), fid=estimator.fid(job[0].features[job[1]])), jobs)
        result["calibration_images"][str(count)] = by_family(add_predictions(known + [dict(row) for row in base if row["pool"] == "target"], ("fid",)))

    result["noise_types"] = {}
    for count in range(1, 5):
        errors = {}
        for kinds in combinations(ARTIFICIAL_NOISES, count):
            rows = [dict(row) for row in base if row["family"] == "realistic" or (row["pool"] == "calibration" and row["corruption"] in kinds)]
            errors[" + ".join(kinds)] = error(add_predictions(rows, ("fid",)), "fid", family="realistic")
        result["noise_types"][str(count)] = {"mean": float(np.mean(list(errors.values()))), "each": errors}

    curves = {"straight_line": PolynomialCurve(1, False), "logit_line": PolynomialCurve(1, True)}
    result["curves"] = {"monotone": by_family(add_predictions([dict(row) for row in base], ("fid",))), **{name: by_family(add_predictions([dict(row) for row in base], ("fid",), fit=curve)) for name, curve in curves.items()}}
    return result


def parts_of_fid(pools: list[Pool], estimator: PerformanceEstimator, config: StudyConfig) -> dict:
    """Use only the centre term, only the spread term, or no covariance shrinkage."""
    size, subsets = config.subset_size, draw_subsets(pools, config)
    root = matrix_square_root(estimator.covariance)

    def parts(job: tuple) -> dict:
        pool, chosen = job
        features = pool.features[chosen].astype(np.float64)
        values = {}
        for name, shrinkage in (("shrunk", True), ("plain", False)):
            mean, covariance = compute_distribution_stats(features, shrinkage)
            overlap = np.linalg.eigvalsh(root @ covariance @ root)
            centre = float(np.sum((estimator.mean - mean) ** 2))
            spread = float(np.trace(estimator.covariance) + np.trace(covariance) - 2 * np.sqrt(np.clip(overlap, 0, None)).sum())
            values[name] = (centre, spread)
        return pool.row(size, fid=sum(values["shrunk"]), mean_only=values["shrunk"][0], covariance_only=values["shrunk"][1], no_shrinkage=sum(values["plain"]))

    methods = ("fid", "mean_only", "covariance_only", "no_shrinkage")
    rows = add_predictions(measure(parts, subsets), methods)
    return {method: by_family(rows, method) for method in methods}


def dimension_by_images(pools: list[Pool], estimator: PerformanceEstimator, config: StudyConfig) -> dict:
    """Intrinsic dimension needs more images than FID."""
    sizes = [size for size in (50, 100, 500, 1000) if size <= len(pools[0].features)]
    jobs = [(pool, size, np.random.default_rng([number, size]).choice(len(pool.features), size, replace=False)) for number, pool in enumerate(pools) for size in sizes]

    def work(job: tuple) -> dict:
        features = job[0].features[job[2]].astype(np.float64)
        return job[0].row(job[1], fid=estimator.fid(features), twonn=compute_twonn(features), pca_spectrum=float(compute_pca_dimension(features)[0]))

    methods = ("fid", "twonn", "pca_spectrum")
    rows = add_predictions(measure(work, jobs), methods)
    return {method: {str(size): by_family(rows, method, images=size) for size in sizes} for method in methods}


def run_further_experiments(config: StudyConfig, device: torch.device, data_root: Path, weights_root: Path, output: Path, models: list[str]) -> None:
    """Run every further experiment and save the results."""
    data = CifarData(device, data_root, weights_root)
    folder = output / "further_experiments/data"
    folder.mkdir(parents=True, exist_ok=True)

    def save(name: str, results: dict) -> None:
        path = folder / f"{name}.json"
        known = json.loads(path.read_text()) if path.exists() and name in ("class_balance", "uneven_classes", "parts_of_fid") else {}
        path.write_text(json.dumps({**known, **results}, indent=2) + "\n")

    for name in models:
        started = time.time()
        seed_everything(config.seed)
        data.load(name)
        reference, labels = data.labelled_reference(config)
        estimator = PerformanceEstimator(reference, labels)
        pools = collect(data, config)
        rows, summary = class_balance(pools, estimator, config, config.seed)
        save("class_balance", {name: summary})
        save("uneven_classes", {name: uneven_classes(pools, estimator, config)})
        save("parts_of_fid", {name: parts_of_fid(pools, estimator, config)})
        few = summary["realistic"][str(max(config.balance_sizes))]["1"]
        print(f"  {name}: one class only, CIFAR-10-C | error {few['fid']:.1f} points with FID, {few['matched_fid']:.1f} with class-matched FID | {time.time() - started:.0f} s", flush=True)
        if name != MAIN_MODEL:
            continue
        kept = [row for row in rows if row["images"] == max(config.balance_sizes) and row["family"] == "realistic"]
        write_csv(folder / "class_balance_subsets.csv", [{key: row[key] for key in ("corruption", "level", "classes", "actual", "fid", "matched_fid", "fid_prediction", "matched_fid_prediction")} for row in kept])
        points, example = one_class_example(pools, reference, labels, estimator, max(config.balance_sizes))
        write_csv(folder / "one_class_latent_space.csv", points)
        save("one_class_example", example)
        save("sample_size", sample_size(pools, estimator, config))
        save("dependencies", dependencies(pools, reference, estimator, config))
        save("dimension_by_images", dimension_by_images(pools, estimator, config))
        print(f"  {name}: sample size, calibration, reference, noise types, curves and intrinsic dimension | {time.time() - started:.0f} s", flush=True)
