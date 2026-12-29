"""The complete study: estimate performance on corrupted data from small unlabelled subsets.

Classification (CIFAR-10) and regression (UTKFace) follow the same protocol.

* reference   - clean training images; they define "where the training data sits"
* calibration - labelled images under four artificial noises; they teach the
                relationship between a latent-space metric and performance
* target      - different images; only their features are used for the prediction

A prediction for an artificial noise never uses that noise for calibration, and
the realistic corruptions are never used for calibration at all.
"""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from torchvision.datasets import CIFAR10

from domain_shift.data.cifar import CIFAR10_MEAN, CIFAR10_STD
from domain_shift.data.corruptions import ARTIFICIAL_NOISES, FACE_CORRUPTIONS, add_noise, corrupt_faces
from domain_shift.data.download import download_cifar10, download_cifar10c, download_utkface, download_weights
from domain_shift.data.utkface import UTKFACE_MEAN, UTKFACE_STD, UTKFaceDataset
from domain_shift.estimation import PerformanceEstimator, fit_monotone_curve
from domain_shift.metrics.geometry import compute_pca_dimension, compute_twonn
from domain_shift.metrics.magnitude_dimension import compute_magnitude_dimension
from domain_shift.metrics.topology import compute_ph_dimension
from domain_shift.models import FeatureExtractor, load_checkpoint
from domain_shift.utils import seed_everything

CLASSIFIERS = {
    "ResNet-18": ("resnet18", "Resnet18_CIFAR10_88.88%.pth"),
    "ResNet-10": ("resnet10", "resnet10_weights.pth"),
    "CNN": ("cnn", "cnn_weights.pth"),
    "ANN": ("ann", "ann_weights.pth"),
}
REGRESSORS = {
    "ResNet-18-like": ("age_resnet18", "age_regressor_resnet_18_like.pth"),
    "ResNet-10-like": ("age_resnet10_like", "age_regressor_resnet_10_like.pth"),
}
METHODS = ("fid", "knn_distance", "pca_spectrum", "magnitude_dimension", "twonn", "phdim")


@dataclass(frozen=True)
class StudyConfig:
    """Sizes used by the study. ``quick`` is a small version for checking an installation."""

    noise_levels: int = 20
    subset_size: int = 100
    subsets_per_condition: int = 10
    sweep_sizes: tuple[int, ...] = (25, 50, 200, 500, 1000)
    sweep_subsets: int = 5
    cifar_reference: int = 10_000
    cifar_pool: int = 5_000
    face_reference: int = 2_000
    face_pool: int = 1_000
    balance_sizes: tuple[int, ...] = (50, 100)
    balance_subsets: int = 5
    uneven_sizes: tuple[int, ...] = (5, 10, 25, 50, 100, 200, 500)
    uneven_shares: tuple[float, ...] = (0.3, 0.5, 0.7)
    uneven_subsets: int = 4
    sample_sizes: tuple[int, ...] = (10, 25, 50, 100, 200, 500, 1000)
    reference_sizes: tuple[int, ...] = (500, 1_000, 2_000, 5_000)
    calibration_sizes: tuple[int, ...] = (200, 500, 1_000, 2_000, 5_000)
    seed: int = 0

    @classmethod
    def quick(cls) -> "StudyConfig":
        return cls(noise_levels=6, subsets_per_condition=4, sweep_sizes=(25, 50, 200), sweep_subsets=3,
                   cifar_reference=1_000, cifar_pool=300, face_reference=300, face_pool=200,
                   balance_sizes=(10, 20), balance_subsets=2, uneven_sizes=(5, 15), uneven_subsets=2, sample_sizes=(10, 50, 100), reference_sizes=(500,), calibration_sizes=(200, 300))


@dataclass
class Condition:
    """One corruption at one intensity, evaluated on the two separate image pools."""

    family: str  # "artificial" or "realistic"
    corruption: str
    level: float
    calibration: tuple[np.ndarray, ...] | None
    target: tuple[np.ndarray, ...]


def _shape_metrics(features: np.ndarray) -> dict[str, float]:
    """Metrics that describe a subset's shape without looking at the training data."""
    with threadpool_limits(1):
        points = features.astype(np.float64)
        count = len(points)
        try:
            phdim = compute_ph_dimension(points, n_min=max(10, count // 5), delta=max(2, count // 20), seed=0)
        except ValueError:
            phdim = float("nan")
        magnitude = compute_magnitude_dimension(points)[0]
        return {
            "pca_spectrum": float(compute_pca_dimension(points)[0]),
            "magnitude_dimension": float("nan") if magnitude is None else magnitude,
            "twonn": compute_twonn(points),
            "phdim": phdim,
        }


def measure_subsets(conditions: Iterator[Condition], reference: np.ndarray, config: StudyConfig, workers: int = -1) -> list[dict]:
    """Draw small subsets from every condition and compute each metric on them."""
    estimator = PerformanceEstimator(reference)
    neighbours = NearestNeighbors(n_neighbors=min(100, len(reference)), algorithm="brute").fit(reference)
    rows = []
    with Parallel(n_jobs=workers) as parallel, ThreadPoolExecutor() as threads:
        for number, condition in enumerate(conditions):
            generator = np.random.default_rng([config.seed, number])
            for pool in ("calibration", "target"):
                data = getattr(condition, pool)
                if data is None:
                    continue
                features, outcome = data[0], data[1]
                confidence = data[2] if len(data) > 2 else None
                base = {"family": condition.family, "corruption": condition.corruption, "level": condition.level, "pool": pool, "actual": float(outcome.mean())}
                drawn = []
                for size in (config.subset_size, *config.sweep_sizes):
                    if size > len(features):
                        continue
                    repeats = config.subsets_per_condition if size == config.subset_size else config.sweep_subsets
                    for repeat in range(repeats):
                        chosen = generator.choice(len(features), size, replace=False)
                        drawn.append((size, repeat, chosen))
                with threadpool_limits(1, user_api="blas"):
                    distances = list(threads.map(lambda item: estimator.fid(features[item[2]]), drawn))
                main = [item[2] for item in drawn if item[0] == config.subset_size]
                shapes = parallel(delayed(_shape_metrics)(features[chosen]) for chosen in main)
                for (size, repeat, chosen), distance in zip(drawn, distances):
                    row = {**base, "images": size, "subset": repeat, "subset_actual": float(outcome[chosen].mean()), "fid": distance}
                    if size == config.subset_size:
                        row["knn_distance"] = float(neighbours.kneighbors(features[chosen])[0].mean())
                        row.update(shapes[repeat])
                        if confidence is not None:
                            row["confidence"] = float(confidence[chosen].mean())
                    rows.append(row)
    return rows


def add_predictions(rows: list[dict], methods: tuple[str, ...], fit=fit_monotone_curve) -> list[dict]:
    """Predict every target subset from calibration subsets of other corruptions only."""
    targets = [row for row in rows if row["pool"] == "target"]
    for size in sorted({row["images"] for row in rows}):
        for held_out in (*ARTIFICIAL_NOISES, None):
            known = [row for row in rows if row["pool"] == "calibration" and row["images"] == size and row["corruption"] != held_out]
            wanted = [row for row in targets if row["images"] == size and (row["corruption"] == held_out if held_out else row["family"] == "realistic")]
            for method in methods:
                if not wanted or method not in wanted[0]:
                    continue
                curve = fit([row[method] for row in known], [row["actual"] for row in known])
                values = np.array([row[method] for row in wanted], dtype=float)
                usable = np.isfinite(values)
                estimates = np.full(len(values), np.nan)
                estimates[usable] = curve.predict(values[usable])
                for row, estimate in zip(wanted, estimates):
                    row[f"{method}_prediction"] = float(estimate)
    return targets


def summarise(targets: list[dict], methods: tuple[str, ...], subset_size: int) -> dict:
    """Mean absolute error of every method, and of FID at every subset size."""
    def error(rows: list[dict], method: str) -> float:
        return float(np.nanmean([abs(row[f"{method}_prediction"] - row["actual"]) for row in rows]))

    main = [row for row in targets if row["images"] == subset_size]
    groups = {name: [row for row in main if row["corruption"] == name] for name in dict.fromkeys(row["corruption"] for row in main)}
    result: dict = {"subset_size": subset_size, "mean_actual": {name: float(np.mean([row["actual"] for row in rows])) for name, rows in groups.items()}}
    result["error"] = {method: {name: error(rows, method) for name, rows in groups.items()} for method in methods}
    for family in ("artificial", "realistic"):
        rows = [row for row in main if row["family"] == family]
        if not rows:
            continue
        fid, actual = np.array([row["fid"] for row in rows]), np.array([row["actual"] for row in rows])
        estimate = np.array([row["fid_prediction"] for row in rows])
        result[family] = {
            "subsets": len(rows),
            "mean_actual": float(actual.mean()),
            "error": {method: error(rows, method) for method in methods},
            "fid_pearson": float(np.corrcoef(fid, actual)[0, 1]),
            "fid_spearman": float(np.corrcoef(np.argsort(np.argsort(fid)), np.argsort(np.argsort(actual)))[0, 1]),
            "prediction_r2": float(1 - np.sum((actual - estimate) ** 2) / np.sum((actual - actual.mean()) ** 2)),
            "fid_error_by_images": {str(size): error([row for row in targets if row["family"] == family and row["images"] == size], "fid") for size in sorted({row["images"] for row in targets})},
        }
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write rows with a stable column order and readable precision."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.6g}" if isinstance(value, float) else value for key, value in row.items()})


def arrange(groups: list[np.ndarray], seed: int) -> list[np.ndarray]:
    """Place groups of images together on one t-SNE map, neighbours next to each other."""
    points = np.concatenate(groups).astype(np.float32)
    if points.shape[1] > 50:
        points = PCA(n_components=50, random_state=seed).fit_transform(points)
    places = TSNE(perplexity=min(50, len(points) // 4), init="pca", random_state=seed).fit_transform(points)
    return np.split(places, np.cumsum([len(group) for group in groups])[:-1])


def embed(reference: np.ndarray, known: dict[str, np.ndarray], shown: list[tuple], size: int, seed: int) -> list[dict]:
    """Arrange training images and the shown images on one map of the latent space.

    ``known`` describes the training images (their class or age). Every entry of
    ``shown`` is a corruption, its level, its features, the measured performance
    and values for each image. Distances on the map have no meaning, so FID and
    the share of training images among the 10 nearest neighbours are measured in
    the full latent space.
    """
    estimator = PerformanceEstimator(reference)
    training, groups = reference[:2000], [entry[2][:size] for entry in shown]
    first, *others = arrange([training, *groups], seed)

    def describe(corruption: str, level: float, places: np.ndarray, same: dict, each: dict[str, np.ndarray]) -> list[dict]:
        columns = {name: np.asarray(values).tolist() for name, values in each.items()}
        return [{"corruption": corruption, "level": level, "x": float(x), "y": float(y), **same, **{name: values[number] for name, values in columns.items()}}
                for number, (x, y) in enumerate(places)]

    rows = describe("training", 0.0, first, {}, known)
    for (corruption, level, _, performance, each), features, places in zip(shown, groups, others):
        nearest = NearestNeighbors(n_neighbors=11).fit(np.concatenate([training, features])).kneighbors(features)[1][:, 1:]
        same = {"fid": estimator.fid(features), "actual": float(performance), "training_neighbours": float((nearest < len(training)).mean())}
        rows += describe(corruption, level, places, same, each)
    return rows


def normaliser(mean, std, device):
    mean, std = (torch.tensor(value, device=device).view(1, 3, 1, 1) for value in (mean, std))
    return lambda images: (images - mean) / std


def to_images(array: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.array(array)).to(device).permute(0, 3, 1, 2).float() / 255


def save_results(output: Path, name: str, targets: list[dict], summary: dict, embedding: list[dict] | None = None) -> None:
    """Save one model's results and add its summary to the shared file."""
    slug = name.lower()
    write_csv(output / f"{slug}_predictions.csv", targets)
    if embedding:
        write_csv(output / f"{slug}_latent_space.csv", embedding)
    path = output / "summary.json"
    combined = json.loads(path.read_text()) if path.exists() else {}
    combined[name] = summary
    path.write_text(json.dumps(combined, indent=2) + "\n")


class CifarData:
    """CIFAR-10 and CIFAR-10-C, and one classifier at a time to evaluate on them."""

    def __init__(self, device: torch.device, data_root: Path, weights_root: Path) -> None:
        root = download_cifar10(data_root / "cifar10")
        self.device, self.weights_root = device, weights_root
        self.train, self.test = CIFAR10(root, train=True), CIFAR10(root, train=False)
        self.labels = np.asarray(self.test.targets)
        self.folder = download_cifar10c(data_root / "cifar10-c")
        self.corruptions = sorted(path.stem for path in self.folder.glob("*.npy") if path.stem != "labels")
        if not np.array_equal(np.load(self.folder / "labels.npy")[:10_000], self.labels):
            raise RuntimeError("CIFAR-10-C labels do not match the CIFAR-10 test set")
        self.normalise = normaliser(CIFAR10_MEAN, CIFAR10_STD, device)

    def load(self, name: str) -> None:
        architecture, checkpoint = CLASSIFIERS[name]
        download_weights(self.weights_root, [checkpoint])
        model = load_checkpoint(architecture, self.weights_root / checkpoint, str(self.device))
        self.extractor = FeatureExtractor(model).to(self.device).eval()
        self.head = list(model.children())[-1]

    def corrupted(self, kind: str, severity: int, part: slice) -> np.ndarray:
        """Images of one CIFAR-10-C corruption for the chosen part of the test set."""
        start = (severity - 1) * 10_000
        return np.load(self.folder / f"{kind}.npy", mmap_mode="r")[start + part.start:start + part.stop]

    @torch.no_grad()
    def evaluate(self, images: np.ndarray, truth: np.ndarray, noise=None, generator=None, batch: int = 1000):
        """Return latent features, whether each prediction is right, its confidence and its class."""
        features, classes, confidence = [], [], []
        for start in range(0, len(images), batch):
            inputs = self.normalise(to_images(images[start:start + batch], self.device))
            if noise:
                inputs = add_noise(inputs, *noise, generator)
            latent = self.extractor(inputs)
            probability, prediction = self.head(latent).softmax(1).max(1)
            features.append(latent.cpu().numpy())
            confidence.append(probability.cpu().numpy())
            classes.append(prediction.cpu().numpy())
        predicted = np.concatenate(classes)
        return np.concatenate(features), (predicted == truth).astype(float), np.concatenate(confidence), predicted

    def reference(self, config: StudyConfig) -> np.ndarray:
        """Features of the training images that stand for the training data."""
        return self.labelled_reference(config)[0]

    def labelled_reference(self, config: StudyConfig) -> tuple[np.ndarray, np.ndarray]:
        """The same features, together with their classes."""
        chosen = np.random.default_rng(config.seed).choice(len(self.train), config.cifar_reference, replace=False)
        labels = np.asarray(self.train.targets)[chosen]
        return self.evaluate(self.train.data[chosen], labels)[0], labels

    def examples(self, config: StudyConfig) -> list[tuple[str, float, tuple[np.ndarray, ...]]]:
        """Clean images and seven corruptions for the picture of the latent space."""
        generator = torch.Generator(device=self.device).manual_seed(config.seed + 1)
        part = cifar_pools(config)["target"]
        images, truth = self.test.data[part], self.labels[part]
        shown = [("clean", 0.0, self.evaluate(images, truth))]
        shown += [("gaussian", level, self.evaluate(images, truth, ("gaussian", level), generator)) for level in (0.2, 0.4, 1.0)]
        return shown + [(kind, 5, self.evaluate(self.corrupted(kind, 5, part), truth)) for kind in ("fog", "contrast", "glass_blur", "impulse_noise")]

    def latent_space(self, config: StudyConfig) -> list[dict]:
        """The map of the latent space with the example corruptions."""
        reference, labels = self.labelled_reference(config)
        shown = [(name, level, data[0], data[1].mean(), {"correct": data[1]}) for name, level, data in self.examples(config)]
        return embed(reference, {"class": np.asarray(self.train.classes)[labels]}, shown, config.subset_size, config.seed)

    def conditions(self, config: StudyConfig) -> Iterator[Condition]:
        """Every artificial noise level, then every CIFAR-10-C corruption."""
        generator = torch.Generator(device=self.device).manual_seed(config.seed)
        pools = cifar_pools(config)
        for kind in ARTIFICIAL_NOISES:
            for level in np.linspace(0, 1, config.noise_levels):
                data = {pool: self.evaluate(self.test.data[part], self.labels[part], (kind, float(level)), generator) for pool, part in pools.items()}
                yield Condition("artificial", kind, round(float(level), 4), **data)
        for kind in self.corruptions:
            for severity in range(1, 6):
                yield Condition("realistic", kind, severity, None, self.evaluate(self.corrupted(kind, severity, pools["target"]), self.labels[pools["target"]]))


def cifar_pools(config: StudyConfig) -> dict[str, slice]:
    """Two parts of the test set that never share an image."""
    return {"calibration": slice(0, config.cifar_pool), "target": slice(5_000, 5_000 + config.cifar_pool)}


def run_classification(config: StudyConfig, device: torch.device, data_root: Path, weights_root: Path, output: Path, models: list[str]) -> None:
    """Estimate CIFAR-10 accuracy under artificial noise and on all of CIFAR-10-C."""
    data = CifarData(device, data_root, weights_root)
    print(f"classification: {len(data.train)} training images, {len(data.test)} test images, {len(data.corruptions)} CIFAR-10-C corruptions", flush=True)
    for name in models:
        started = time.time()
        seed_everything(config.seed)
        data.load(name)
        reference = data.reference(config)
        clean = data.evaluate(data.test.data, data.labels)[1].mean()
        methods = (*METHODS, "confidence")
        targets = add_predictions(measure_subsets(data.conditions(config), reference, config), methods)
        summary = summarise(targets, methods, config.subset_size)
        summary.update(clean_test_accuracy=float(clean), feature_dimensions=reference.shape[1], config=asdict(config))
        save_results(output / "classification/data", name, targets, summary, data.latent_space(config))
        print(f"  {name}: clean accuracy {100 * clean:.2f}% | FID error {100 * summary['artificial']['error']['fid']:.2f} points on unseen artificial noise, "
              f"{100 * summary['realistic']['error']['fid']:.2f} on CIFAR-10-C ({config.subset_size} images) | {time.time() - started:.0f} s", flush=True)


def run_regression(config: StudyConfig, device: torch.device, data_root: Path, weights_root: Path, output: Path, models: list[str]) -> None:
    """Estimate UTKFace age-prediction error under artificial noise.

    The same calibration is also applied to blur, compression, brightness and
    contrast; those results are saved separately with the further experiments.
    """
    download_weights(weights_root, [REGRESSORS[name][1] for name in models])
    dataset = UTKFaceDataset(download_utkface(data_root / "utkface"))
    samples = sorted(dataset.samples, key=lambda sample: sample[0].name)
    count = config.face_reference + 2 * config.face_pool
    order = np.random.default_rng(config.seed).permutation(len(samples))[:count]
    ages = np.array([samples[index][1] for index in order])

    def read(index: int) -> np.ndarray:
        return np.asarray(Image.open(samples[index][0]).convert("RGB").resize((224, 224), Image.BILINEAR))

    with ThreadPoolExecutor() as threads:
        faces = np.stack(list(threads.map(read, order)))
    first, second = config.face_reference, config.face_reference + config.face_pool
    parts = {"reference": slice(0, first), "calibration": slice(first, second), "target": slice(second, count)}
    normalise = normaliser(UTKFACE_MEAN, UTKFACE_STD, device)
    print(f"regression: {len(samples)} unique UTKFace images, {count} used here", flush=True)

    for name in models:
        started = time.time()
        seed_everything(config.seed)
        architecture, checkpoint = REGRESSORS[name]
        model = load_checkpoint(architecture, weights_root / checkpoint, str(device))

        @torch.no_grad()
        def predict(part, noise=None, realistic=None, generator=None, batch=100):
            features, estimates = [], []
            for start in range(part.start, part.stop, batch):
                stop = min(start + batch, part.stop)
                images = to_images(faces[start:stop], device)
                if realistic:
                    images = corrupt_faces(images, *realistic)
                images = normalise(images)
                if noise:
                    images = add_noise(images, *noise, generator)
                prediction, latent = model(images)
                features.append(latent.cpu().numpy())
                estimates.append(prediction.squeeze(1).cpu().numpy())
            return np.concatenate(features), np.concatenate(estimates)

        def evaluate(part, *corruption, **options):
            features, estimates = predict(part, *corruption, **options)
            return features, (estimates - ages[part]) ** 2

        def latent_space() -> list[dict]:
            generator = torch.Generator(device=device).manual_seed(config.seed + 1)
            shown = []
            for kind, level in (("clean", 0.0), ("gaussian", 0.2), ("gaussian", 0.4), ("gaussian", 1.0), ("uniform", 0.5), ("uniform", 1.0), ("salt_and_pepper", 0.2), ("speckle", 0.6)):
                features, estimates = predict(parts["target"], None if kind == "clean" else (kind, level), generator=generator)
                shown.append((kind, level, features, ((estimates - ages[parts["target"]]) ** 2).mean(), {"age": ages[parts["target"]], "predicted": estimates}))
            return embed(reference, {"age": ages[parts["reference"]]}, shown, config.subset_size, config.seed)

        reference, _ = evaluate(parts["reference"])
        clean = evaluate(parts["target"])[1].mean()

        def conditions() -> Iterator[Condition]:
            generator = torch.Generator(device=device).manual_seed(config.seed)
            for kind in ARTIFICIAL_NOISES:
                for level in np.linspace(0, 1, config.noise_levels):
                    data = {pool: evaluate(parts[pool], (kind, float(level)), generator=generator) for pool in ("calibration", "target")}
                    yield Condition("artificial", kind, round(float(level), 4), **data)
            for kind in FACE_CORRUPTIONS:
                for severity in range(1, 6):
                    yield Condition("realistic", kind, severity, None, evaluate(parts["target"], realistic=(kind, severity)))

        targets = add_predictions(measure_subsets(conditions(), reference, config), METHODS)
        for family, folder in (("artificial", "regression"), ("realistic", "further_experiments/data/age_realistic")):
            rows = [row for row in targets if row["family"] == family]
            summary = summarise(rows, METHODS, config.subset_size)
            summary.update(clean_mse=float(clean), feature_dimensions=reference.shape[1], config=asdict(config))
            if family == "artificial":
                save_results(output / "regression/data", name, rows, summary, latent_space())
                error = summary[family]
            elif name == "ResNet-18-like":
                save_results(output / folder, name, rows, summary)
        print(f"  {name}: clean MSE {clean:.1f} | FID error {error['error']['fid']:.1f} MSE on unseen artificial noise, where the mean MSE is {error['mean_actual']:.0f} "
              f"({config.subset_size} images) | {time.time() - started:.0f} s", flush=True)
