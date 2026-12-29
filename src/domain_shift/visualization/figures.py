"""Draw every figure and table of the study from the saved results."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.patheffects
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

INK, MUTED, GRID, AXIS, CLOUD = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#c9ccd1"
AGE_RAMP = ("#dfe2e6", "#9ea3ab", "#33373d")
BLUE, ORANGE, AQUA, YELLOW, SLATE = "#257de0", "#f47230", "#00b894", "#f2a600", "#4b5563"
NAMES = {
    "salt_and_pepper": "Salt-and-pepper", "clean": "Clean images", "jpeg_compression": "JPEG compression",
    "fid": "FID", "knn_distance": "KNN distance", "pca_spectrum": "PCA spectrum", "magnitude_dimension": "Magnitude Dimension",
    "twonn": "2NN", "phdim": "PHDim", "confidence": "Model confidence",
}
FAMILY = {
    ("classification", "artificial"): "Artificial noise", ("classification", "realistic"): "CIFAR-10-C",
    ("regression", "artificial"): "Artificial noise", ("regression", "realistic"): "Blur, compression, brightness and contrast",
}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 10, "text.hinting": "none",
    "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": AXIS, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED,
    "ytick.color": MUTED, "legend.frameon": False, "lines.linewidth": 2, "lines.solid_capstyle": "round", "savefig.dpi": 160,
})


def label(name: str) -> str:
    return NAMES.get(name, name.replace("_", " ").capitalize())


def read_rows(path: Path) -> list[dict]:
    """Read a results table, turning numeric columns into floats."""
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if key not in ("family", "corruption", "pool", "class"):
                row[key] = float(value) if value else float("nan")
    return rows


def _number(value: float) -> str:
    return f"{value:,.0f}" if value >= 100 else f"{value:.1f}"


def _scale(task: str) -> tuple[float, str]:
    return (100.0, "accuracy (%)") if task == "classification" else (1.0, "MSE (years²)")


def _finish(figure, path: Path, title: str, subtitle: str, legend=None, top: float = 0.0) -> None:
    height = figure.get_figheight()
    figure.text(0.008, 1 - 0.10 / height, title, fontsize=14, fontweight="bold", va="top")
    figure.text(0.008, 1 - 0.40 / height, subtitle, fontsize=10, color=MUTED, va="top")
    if legend:
        figure.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.0, 1 - 0.60 / height), ncols=len(legend), labelcolor=MUTED, handletextpad=0.5, columnspacing=1.6)
    figure.tight_layout(rect=(0, 0, 1, 1 - (0.95 if legend else 0.70) / height), h_pad=1.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def _dot(color: str, text: str):
    return plt.Line2D([], [], marker="o", linestyle="", color=color, markeredgecolor="white", markersize=8, label=text)


def _line(color: str, text: str):
    return plt.Line2D([], [], color=color, marker="o", markeredgecolor="white", markersize=7, label=text)


def _shown_groups(rows: list[dict]) -> dict[tuple, list[dict]]:
    """The new images of every corruption and level, in the order of the panels."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        if row["corruption"] != "training":
            groups.setdefault((row["corruption"], row["level"]), []).append(row)
    return groups


def _describe_panel(axis, task: str, name: str, level: float, group: list[dict]) -> None:
    """Write the corruption, its FID and the performance above a panel."""
    artificial = name in ("gaussian", "uniform", "salt_and_pepper", "speckle")
    title = label(name) if name == "clean" else f"{label(name)} noise, level {level:g}" if artificial else f"{label(name)}, severity {level:g}"
    axis.set_title(title, pad=20)
    performance = f"accuracy {100 * group[0]['actual']:.0f}%" if task == "classification" else f"MSE {_number(group[0]['actual'])}"
    axis.text(0, 1.03, f"FID {_number(group[0]['fid'])}  ·  {performance}", transform=axis.transAxes, color=MUTED, fontsize=9.5)


def _same_class_neighbours(cloud: np.ndarray, classes: np.ndarray) -> float:
    """How often the 10 nearest training images on the map share the class."""
    distances = ((cloud[:, None] - cloud[None]) ** 2).sum(2)
    nearest = np.argsort(distances, axis=1)[:, 1:11]
    return float((classes[nearest] == classes[:, None]).mean())


def _name_places(axis, cloud: np.ndarray, groups: dict[str, np.ndarray]) -> None:
    """Write the name of each group of training images above its densest part."""
    for name, members in groups.items():
        points = cloud[members]
        distances = np.linalg.norm(points[:, None] - points[None], axis=2)
        near = distances[np.sort(distances, axis=1)[:, len(points) // 3].argmin()]
        core = points[near <= 1.3 * np.quantile(near, 0.4)]
        axis.annotate(name, (np.median(core[:, 0]), core[:, 1].max()), xytext=(0, 1), textcoords="offset points", ha="center", fontsize=9, color=INK,
                      path_effects=[matplotlib.patheffects.withStroke(linewidth=2.5, foreground="white")])


def draw_latent_space(task: str, model: str, rows: list[dict], path: Path) -> None:
    """Show on one t-SNE map where corrupted images lie among the training images."""
    training, groups = [row for row in rows if row["corruption"] == "training"], _shown_groups(rows)
    cloud, size = np.array([(row["x"], row["y"]) for row in training]), len(next(iter(groups.values())))
    if task == "classification":
        classes = np.array([row["class"] for row in training])
        color, good = CLOUD, lambda row: row["correct"] > 0
        together = _same_class_neighbours(cloud, classes)
        names = {name: classes == name for name in dict.fromkeys(classes)} if together > 0.5 else {}
        stay = np.median([group[0]["training_neighbours"] for (name, _), group in groups.items() if name != "clean"]) > 0.5
        title = "Most corrupted images stay among the training images of this model" if stay else "Corrupted images leave the classes of the training data"
        subtitle = ("Each grey island is one class of the training data." if together > 0.9 else "The names mark the classes of the training data." if names
                    else "This model separates the classes poorly, so they form no islands.")
        legend = [_dot(CLOUD, f"{len(training):,} training images"), _dot(BLUE, f"{size} new images: classified correctly"), _dot(ORANGE, "classified wrongly")]
    else:
        ages = np.array([row["age"] for row in training])
        ramp = matplotlib.colors.LinearSegmentedColormap.from_list("age", AGE_RAMP)
        color, good = ramp(np.clip(ages / 90, 0, 1)), lambda row: abs(row["predicted"] - row["age"]) <= 10
        names = {"young": ages <= np.quantile(ages, 0.05), "old": ages >= np.quantile(ages, 0.97)}
        title = "Noise moves faces towards the old end of the latent space"
        subtitle = "Training images run from light (young) to dark (old)."
        legend = [_dot(ramp(0.45), f"{len(training):,} training images"), _dot(BLUE, f"{size} new images: age estimated within 10 years"), _dot(ORANGE, "more than 10 years off")]
    figure, axes = plt.subplots(2, 4, figsize=(12, 7.1), sharex=True, sharey=True)
    for axis, ((name, level), group) in zip(axes.flat, groups.items()):
        axis.scatter(*cloud.T, s=7, color=color, linewidths=0)
        axis.scatter([row["x"] for row in group], [row["y"] for row in group], s=26, color=[BLUE if good(row) else ORANGE for row in group], edgecolors="white", linewidths=0.6)
        _describe_panel(axis, task, name, level, group)
        axis.set(xticks=[], yticks=[])
        axis.margins(0.05, 0.08)
        axis.grid(False)
    _name_places(axes[0, 0], cloud, names)
    _finish(figure, path, title, f"t-SNE map of the {model} latent space. {subtitle}", legend)


def draw_scatter(task: str, results: dict[str, list[dict]], size: int, path: Path) -> None:
    """FID against the measured performance of every small subset, one panel per model."""
    scale, unit = _scale(task)
    columns = 2
    lines = int(np.ceil(len(results) / columns))
    figure, axes = plt.subplots(lines, columns, figsize=(11, 3.9 * lines + 1), squeeze=False)
    for axis, (model, rows) in zip(axes.flat, results.items()):
        main = [row for row in rows if row["images"] == size]
        for family, color in (("realistic", ORANGE), ("artificial", BLUE)):
            points = [row for row in main if row["family"] == family]
            axis.scatter([row["fid"] for row in points], [scale * row["subset_actual"] for row in points], s=20, color=color, alpha=0.65, edgecolors="white", linewidths=0.4)
        order = np.corrcoef(*(np.argsort(np.argsort([row[key] for row in main])) for key in ("fid", "subset_actual")))[0, 1]
        axis.set_title(f"{model}  ·  rank correlation {order:.2f}".replace("-0.", "−0."))
        axis.set(xlabel="FID to the training data", ylabel=f"measured {unit}")
        axis.set_ylim((0, 100) if task == "classification" else (0, None))
        axis.set_xlim(0, None)
        for direction in (axis.xaxis, axis.yaxis):
            direction.set_major_locator(matplotlib.ticker.MaxNLocator(8, steps=[1, 2, 5, 10], integer=True))
            direction.set_major_formatter(lambda value, _: f"{value:,.0f}")
    count = len([row for row in next(iter(results.values())) if row["images"] == size])
    outcome = "accuracy falls" if task == "classification" else "error rises"
    _finish(figure, path, f"As FID grows, {outcome}", f"Each dot is a subset of {size} test images with one corruption at one level ({count:,} subsets per model).",
            [_dot(color, FAMILY[task, family]) for family, color in (("artificial", BLUE), ("realistic", ORANGE)) if any(row["family"] == family for row in next(iter(results.values())))])


def draw_lines(task: str, model: str, rows: list[dict], family: str, size: int, path: Path) -> None:
    """Actual performance and the estimate from FID, by corruption level."""
    scale, unit = _scale(task)
    main = [row for row in rows if row["images"] == size and row["family"] == family]
    kinds = list(dict.fromkeys(row["corruption"] for row in main))
    columns = {4: 4, 5: 5}.get(len(kinds), 5)
    lines = int(np.ceil(len(kinds) / columns))
    figure, axes = plt.subplots(lines, columns, figsize=(2.75 * columns + 0.4 if columns > 4 else 12.5, 2.35 * lines + 1.3 if lines > 1 else 4.3), sharex=True, sharey=True, squeeze=False)
    highest = 0.0
    for axis, kind in zip(axes.flat, kinds):
        group = [row for row in main if row["corruption"] == kind]
        levels = sorted({row["level"] for row in group})
        actual = [scale * next(row["actual"] for row in group if row["level"] == level) for level in levels]
        estimates = np.array([[scale * row["fid_prediction"] for row in group if row["level"] == level] for level in levels])
        axis.fill_between(levels, estimates.min(1), estimates.max(1), color=ORANGE, alpha=0.16, linewidth=0)
        size_ = 5 if len(levels) > 6 else 7
        axis.plot(levels, actual, color=BLUE, marker="o", markersize=size_, markeredgecolor="white", markeredgewidth=0.8)
        axis.plot(levels, estimates.mean(1), color=ORANGE, marker="o", markersize=size_, markeredgecolor="white", markeredgewidth=0.8)
        error = np.mean(np.abs(estimates - np.array(actual)[:, None]))
        axis.set_title(label(kind), pad=18)
        axis.text(0, 1.03, f"average error {error:.1f} points" if task == "classification" else f"average error {error:,.0f}", transform=axis.transAxes, fontsize=9, color=MUTED)
        highest = max(highest, estimates.max(), max(actual))
        axis.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
        if family == "realistic":
            axis.set_xticks(levels)
    for index, axis in enumerate(axes.flat):
        if index >= len(kinds):
            axis.axis("off")
        elif index + columns >= len(kinds):
            axis.set_xlabel("noise level" if family == "artificial" else "severity")
            axis.tick_params(labelbottom=True)
    axes[0, 0].set_ylim(0, 100 if task == "classification" else 1.05 * highest)
    for axis in axes[:, 0]:
        axis.set_ylabel(unit)
    known = "The noise shown in a panel was never used for calibration." if family == "artificial" else "Calibration used the four artificial noises only, never these images."
    what = "accuracy" if task == "classification" else "error"
    _finish(figure, path, f"Estimated and actual {what}: {FAMILY[task, family]}, {model}", f"Estimates use {size} unlabelled images. {known}",
            [_line(BLUE, f"Actual {what}"), _line(ORANGE, "Estimated from FID"), plt.Rectangle((0, 0), 1, 1, color=ORANGE, alpha=0.16, linewidth=0, label="Range over repeated subsets")])


def labelling_error(rows: list[dict], family: str) -> dict[int, float]:
    """Average error made by labelling the same images and measuring performance on them."""
    sizes = sorted({int(row["images"]) for row in rows})
    return {size: float(np.mean([abs(row["subset_actual"] - row["actual"]) for row in rows if row["images"] == size and row["family"] == family])) for size in sizes}


def draw_image_count(task: str, summary: dict, results: dict[str, list[dict]], path: Path) -> None:
    """Average estimation error against the number of images, with and without labels."""
    # Labelling most of a pool would look better than it is, so those sizes are left out.
    pool = next(iter(summary.values()))["config"]["cifar_pool" if task == "classification" else "face_pool"]
    families = [family for family in ("artificial", "realistic") if family in next(iter(summary.values()))]
    figure, axes = plt.subplots(1, len(families), figsize=(11 if len(families) > 1 else 9, 4.5), sharey=True, squeeze=False)
    axes = axes[0]
    for axis, family in zip(axes, families):
        ends = []
        for (model, values), color in zip(summary.items(), (BLUE, ORANGE, AQUA, YELLOW)):
            errors = values[family]["fid_error_by_images"]
            sizes = [int(size) for size in errors]
            share = 100 * np.array(list(errors.values())) / (1 if task == "classification" else values[family]["mean_actual"])
            axis.plot(sizes, share, color=color, marker="o", markersize=7, markeredgecolor="white")
            ends.append([share[-1], model, share[-1]])
        share = {size: np.mean([100 * labelling_error(results[model], family)[size] / (1 if task == "classification" else summary[model][family]["mean_actual"]) for model in summary]) for size in sizes if size <= pool / 5}
        axis.plot(list(share), list(share.values()), color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
        if max(share) == sizes[-1]:
            ends.append([share[sizes[-1]], "Labelled by hand", share[sizes[-1]]])
        ends.sort()
        gap = 0.055 * max(axis.get_ylim()[1], 1)
        for previous, current in zip(ends, ends[1:]):
            current[0] = max(current[0], previous[0] + gap)
        for height, model, value in ends:
            axis.annotate(f"{model}: {value:.1f}", (sizes[-1], value), xytext=(sizes[-1] * 1.15, height), color=INK, fontsize=9, va="center")
        axis.set(xscale="log", xlabel="number of images", title=FAMILY[task, family], xlim=(sizes[0] * 0.85, sizes[-1] * 5.5))
        axis.set_xticks(sizes, [f"{size:,}" for size in sizes])
        axis.minorticks_off()
    axes[0].set_ylim(0, None)
    axes[0].set_ylabel("average error (accuracy points)" if task == "classification" else "average error (% of the mean MSE)")
    _finish(figure, path, "How many images are needed", "Average gap between the FID estimate and the actual " + ("accuracy" if task == "classification" else "MSE") + ", for corruptions that were not used in calibration. FID needs no labels.",
            [*(_line(color, model) for model, color in zip(summary, (BLUE, ORANGE, AQUA, YELLOW))), plt.Line2D([], [], color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)), label="Same images labelled by hand (average)")])


def draw_calibration(rows: list[dict], summary: dict, path: Path) -> None:
    """The fitted curve on 800 noisy subsets, and its test on CIFAR-10-C."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    groups = {family: [row for row in rows if row["family"] == family] for family in ("artificial", "realistic")}
    axes[0].scatter([row["fid"] for row in groups["artificial"]], [100 * row["actual"] for row in groups["artificial"]], s=20, color=BLUE, alpha=0.6, edgecolors="white", linewidths=0.4)
    grid = np.linspace(0, max(row["fid"] for row in rows), 200)
    axes[0].plot(grid, 100 / (1 + np.exp(-(summary["intercept"] + summary["slope"] * grid))), color=INK)
    axes[0].set(xlabel="FID to the clean images", ylabel="actual accuracy (%)", xlim=(0, None), ylim=(0, 100))
    axes[0].set_title(f"Calibration: {len(groups['artificial'])} noisy subsets, R² {summary['calibration_r2']:.2f}")
    axes[1].plot([0, 100], [0, 100], color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    axes[1].scatter([100 * row["actual"] for row in groups["realistic"]], [100 * row["estimated"] for row in groups["realistic"]], s=34, color=ORANGE, edgecolors="white", linewidths=0.6)
    axes[1].set(xlabel="actual accuracy (%)", ylabel="accuracy estimated from FID (%)", xlim=(0, 100), ylim=(0, 100))
    axes[1].set_title(f"Test: {len(groups['realistic'])} CIFAR-10-C subsets, average error {100 * summary['cifar10c_mean_absolute_error']:.1f} points")
    _finish(figure, path, f"From FID to accuracy: {summary['model']}, 500 images per subset", "Left: the curve fitted on artificial noise. Right: the same curve on corruptions it has never seen. Dashed: a perfect estimate.")


def write_tables(task: str, summary: dict, path: Path) -> None:
    """Write the error of every method for every corruption as Markdown tables."""
    lines = []
    for model, values in summary.items():
        families = [family for family in ("artificial", "realistic") if family in values]
        methods = sorted(values["error"], key=lambda method: sum(values[family]["error"][method] for family in families))
        scale, digits = (100, 1) if task == "classification" else (1, 0)
        lines += [f"## {model}", "", "| Corruption | Mean actual | " + " | ".join(label(method) for method in methods) + " |", "|:--|" + "--:|" * (len(methods) + 1)]
        for name, actual in values["mean_actual"].items():
            lines.append(f"| {label(name)} | {scale * actual:.{digits}f} | " + " | ".join(f"{scale * values['error'][method][name]:.{digits}f}" for method in methods) + " |")
        for family in families:
            lines.append(f"| **{FAMILY[task, family]}, mean** | {scale * values[family]['mean_actual']:.{digits}f} | " + " | ".join(f"**{scale * values[family]['error'][method]:.{digits}f}**" for method in methods) + " |")
        lines.append("")
    unit = "accuracy points" if task == "classification" else "MSE"
    path.write_text(f"# Mean absolute error of every method ({unit}), {next(iter(summary.values()))['subset_size']} unlabelled images\n\n" + "\n".join(lines))


def _panel(axis, series: list[tuple[str, dict, str]], title: str, xlabel: str, log: bool = True, dashed: tuple[str, ...] = (), digits: int = 1) -> None:
    """One panel of named lines; every line is labelled at its right end."""
    ends = []
    names = list(series[0][1])
    places = [float(name) for name in names] if log else list(range(len(names)))
    for name, values, color in series:
        heights = [values[key] for key in names]
        if name in dashed:
            axis.plot(places, heights, color=color, linewidth=1.5, linestyle=(0, (6, 4)))
        else:
            axis.plot(places, heights, color=color, marker="o", markersize=7, markeredgecolor="white")
        ends.append([heights[-1], name, heights[-1]])
    axis.set_ylim(0, 1.06 * max(max(values.values()) for _, values, _ in series))
    ends.sort()
    gap = 0.065 * axis.get_ylim()[1]
    for previous, current in zip(ends, ends[1:]):
        current[0] = max(current[0], previous[0] + gap)
    start = places[-1] * 1.13 if log else places[-1] + 0.12
    for height, name, value in ends:
        axis.annotate(f"{name}: {value:,.{digits}f}", (places[-1], value), xytext=(start, height), color=INK, fontsize=9, va="center")
    if log:
        axis.set(xscale="log", xlim=(places[0] * 0.85, places[-1] * (places[-1] / places[0]) ** 0.55))
        axis.minorticks_off()
    else:
        axis.set_xlim(-0.2, places[-1] * 1.62)
    axis.set_xticks(places, [f"{float(name):,.0f}" for name in names])
    axis.set(title=title, xlabel=xlabel)


def draw_class_balance(summary: dict, path: Path) -> None:
    """Estimation error against the number of classes in the sample."""
    model, values = next(iter(summary.items()))
    size = list(values["realistic"])[-1]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for axis, family in zip(axes, ("artificial", "realistic")):
        groups = values[family][size]
        order = sorted(groups, key=int)
        series = [(name, {count: groups[count][key] for count in order}, color) for name, key, color in (
            ("FID", "fid", BLUE), ("Class-matched FID", "matched_fid", ORANGE), ("Model confidence", "confidence", AQUA))]
        _panel(axis, series, FAMILY["classification", family], "number of classes in the sample", log=False)
    axes[0].set_ylim(0, 1.08 * max(group["fid"] for family in ("artificial", "realistic") for group in values[family][size].values()))
    axes[0].set_ylabel("average error (accuracy points)")
    _finish(figure, path, "Samples that cover only a few classes", f"{model}, {size} unlabelled images. Class-matched FID compares them with training data of the class mix that the model predicts.",
            [_line(BLUE, "FID"), _line(ORANGE, "Class-matched FID"), _line(AQUA, "Model confidence")])


def draw_class_balance_estimates(rows: list[dict], images: str, path: Path) -> None:
    """Estimated against actual accuracy for samples from one class."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 5.4), sharex=True, sharey=True)
    chosen = [row for row in rows if row["classes"] == 1]
    for axis, (name, key, color) in zip(axes, (("FID", "fid", BLUE), ("Class-matched FID", "matched_fid", ORANGE))):
        actual, estimate = (np.array([100 * row[column] for row in chosen]) for column in ("actual", f"{key}_prediction"))
        axis.plot([0, 100], [0, 100], color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
        axis.scatter(actual, estimate, s=20, color=color, alpha=0.65, edgecolors="white", linewidths=0.4)
        axis.set(xlabel="actual accuracy on that class (%)", xlim=(0, 101), ylim=(0, 101))
        axis.set_title(f"{name}  ·  average error {np.abs(actual - estimate).mean():.1f} points")
    axes[0].set_ylabel("estimated accuracy (%)")
    _finish(figure, path, "One class only: the estimate before and after class matching", f"CIFAR-10-C, ResNet-18. Each dot is {images} images of a single class ({len(chosen):,} samples). Dashed: a perfect estimate.")


def draw_uneven_classes(summary: dict, path: Path, share: str = "0.5") -> None:
    """Error by number of images, for a random mix of classes and for one dominant class."""
    mixes = (("random", "random mix of all classes"), (share, f"one class makes up {float(share):.0%} of the images"))
    figure, axes = plt.subplots(2, len(summary), figsize=(3.1 * len(summary), 6.6), sharex=True, sharey=True, squeeze=False)
    for column, (model, sizes) in zip(axes.T, summary.items()):
        images = sorted(sizes, key=int)
        for axis, (mix, text) in zip(column, mixes):
            for key, color in (("fid", BLUE), ("matched_fid", ORANGE)):
                axis.plot([int(size) for size in images], [sizes[size][mix][key] for size in images], color=color, marker="o", markersize=6, markeredgecolor="white")
            axis.set_title(model)
            axis.set_xscale("log")
            axis.minorticks_off()
            axis.set_xticks([int(size) for size in images], images)
        column[-1].set_xlabel("number of unlabelled images")
    highest = max(sizes[size][mix][key] for sizes in summary.values() for size in sizes for mix, _ in mixes for key in ("fid", "matched_fid"))
    axes[0, 0].set_ylim(0, 1.06 * highest)
    for axis, (_, text) in zip(axes[:, 0], mixes):
        axis.set_ylabel(f"{text}\naverage error (points)")
    _finish(figure, path, "Class matching helps when the classes are uneven", "CIFAR-10-C. Top: the images are a random mix of all classes. "
            f"Bottom: one class makes up {float(share):.0%} of them.", [_line(BLUE, "FID"), _line(ORANGE, "Class-matched FID")])


def draw_dispersion(uneven: dict, balance: dict, path: Path, size: str = "100") -> None:
    """FID, class-matched FID and the dispersion score against the share of the most common class."""
    methods = (("FID", "fid", BLUE, "o"), ("Class-matched FID", "matched_fid", ORANGE, "o"), ("Dispersion score", "dispersion", SLATE, "s"))
    figure, axes = plt.subplots(1, len(uneven), figsize=(3.1 * len(uneven), 4.1), sharey=True, squeeze=False)
    highest = 0.0
    for axis, (model, sizes) in zip(axes[0], uneven.items()):
        mixes = {"mixed": sizes[size]["random"], **{f"{float(share):.0%}": values for share, values in sizes[size].items() if share != "random"}, "100%": balance[model]["realistic"][size]["1"]}
        for _, key, color, marker in methods:
            values = [mix[key] for mix in mixes.values()]
            axis.plot(range(len(mixes)), values, color=color, marker=marker, markersize=6, markeredgecolor="white")
            highest = max(highest, *values)
        axis.set_title(model)
        axis.set_xticks(range(len(mixes)), mixes)
        axis.set_xlabel("share of the most common class")
    axes[0, 0].set_ylim(0, 1.06 * highest)
    axes[0, 0].set_ylabel("average error (accuracy points)")
    _finish(figure, path, "Class matching and the dispersion score on uneven classes", f"CIFAR-10-C, {size} unlabelled images. \"Mixed\" is a random mix of all classes; at 100% only one class is present.",
            [plt.Line2D([], [], color=color, marker=marker, markersize=6, markeredgecolor="white", label=name) for name, _, color, marker in methods])


def draw_one_class(rows: list[dict], example: dict, path: Path) -> None:
    """Why FID misreads a sample from one class."""
    points = {group: np.array([(float(row["x"]), float(row["y"])) for row in rows if row["group"] == group]) for group in ("other classes", "same class", "new images")}
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.9), sharex=True, sharey=True)
    for axis, title, key in ((axes[0], "Compared with all training images", "fid"), (axes[1], "Compared with the same class", "matched_fid")):
        axis.scatter(*points["other classes"].T, s=7, color=CLOUD, linewidths=0)
        axis.scatter(*points["same class"].T, s=9 if key == "matched_fid" else 7, color=YELLOW if key == "matched_fid" else CLOUD, linewidths=0)
        axis.scatter(*points["new images"].T, s=26, color=BLUE, edgecolors="white", linewidths=0.6)
        axis.set_title(f"{title}: FID {example[key]:.0f}")
        axis.set(xticks=[], yticks=[])
        axis.grid(False)
    _finish(figure, path, "Clean images of one class look shifted, although nothing is corrupted", f"t-SNE map with {example['images']} clean images of cars. {example['images']} clean images of all classes have an FID of {example['all_classes_fid']:.0f}.",
            [_dot(CLOUD, "Training images"), _dot(YELLOW, "Training images of the same class"), _dot(BLUE, "New images")])


def draw_sample_size(results: dict, path: Path) -> None:
    """How FID reacts to the number of images."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    levels = results["gaussian_fid"]
    series = [("Clean" if float(level) == 0 else f"Noise {float(level):.1f}", values, color) for (level, values), color in zip(levels.items(), (BLUE, ORANGE, AQUA, YELLOW))]
    _panel(axes[0], series, "FID of the same data", "number of images", digits=0)
    axes[0].set_ylabel("FID to the training data")
    other = next(key for key in results if key.startswith("error_calibrated"))
    largest = other.rsplit("_", 1)[1]
    pick = lambda name: {size: values["realistic"] for size, values in results[name].items()}
    _panel(axes[1], [("Same size", pick("error_same_size"), BLUE), (f"{int(largest):,} images", pick(other), ORANGE)], "Error on CIFAR-10-C, by calibration size", "number of images")
    axes[1].set_ylabel("average error (accuracy points)")
    _finish(figure, path, "FID rises when there are fewer images, so small samples need a calibration of the same size", "ResNet-18. Left: Gaussian noise at four levels. Right: calibrating with subsets of the same size, or with large ones.")


def draw_dependencies(results: dict, path: Path) -> None:
    """Error against the size of each ingredient of the method."""
    figure, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), sharey=True)
    for axis, key, title, xlabel in ((axes[0], "calibration_images", "Labelled calibration images", "number of labelled images"), (axes[1], "reference_images", "Training images", "number of training images")):
        series = [(name, {size: values[family] for size, values in results[key].items()}, color) for name, family, color in (("Noise", "artificial", BLUE), ("CIFAR-10-C", "realistic", ORANGE))]
        _panel(axis, series, title, xlabel)
    _panel(axes[2], [("CIFAR-10-C", {count: values["mean"] for count, values in results["noise_types"].items()}, ORANGE)], "Noise types in the calibration", "number of noise types", log=False)
    axes[0].set_ylim(0, 1.1 * max(max(values.values()) for key in ("calibration_images", "reference_images") for values in results[key].values()) if max(max(v.values()) for v in results["calibration_images"].values()) > max(v["mean"] for v in results["noise_types"].values()) else 1.1 * max(v["mean"] for v in results["noise_types"].values()))
    axes[0].set_ylabel("average error (accuracy points)")
    _finish(figure, path, "What the calibration needs", "ResNet-18, 100 unlabelled images per estimate. One ingredient changes at a time.", [_line(BLUE, "Artificial noise"), _line(ORANGE, "CIFAR-10-C")])


def draw_dimension(results: dict, path: Path) -> None:
    """Intrinsic dimension against FID by number of images."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for axis, family in zip(axes, ("artificial", "realistic")):
        _panel(axis, [(name, {size: values[family] for size, values in results[key].items()}, color) for name, key, color in (("FID", "fid", BLUE), ("PCA spectrum", "pca_spectrum", ORANGE), ("2NN", "twonn", AQUA))],
               FAMILY["classification", family], "number of images")
    axes[0].set_ylim(0, 1.08 * max(value for sizes in results.values() for values in sizes.values() for value in values.values()))
    axes[0].set_ylabel("average error (accuracy points)")
    _finish(figure, path, "Intrinsic dimension stays far behind FID, even with 1,000 images", "ResNet-18. Average gap between the estimated and the actual accuracy, for corruptions that were not used in calibration.",
            [_line(BLUE, "FID"), _line(ORANGE, "PCA spectrum"), _line(AQUA, "2NN")])


def draw_further(folder: Path) -> None:
    """Draw every further experiment that has saved results."""
    data, figures = folder / "data", folder / "figures"
    load = lambda name: json.loads((data / f"{name}.json").read_text())
    if (data / "class_balance.json").exists():
        draw_class_balance(load("class_balance"), figures / "class_balance.png")
    if (data / "uneven_classes.json").exists():
        uneven, balance = load("uneven_classes"), load("class_balance")
        draw_uneven_classes(uneven, figures / "uneven_classes.png")
        shared = set(next(iter(uneven.values()))) & set(next(iter(balance.values()))["realistic"])
        draw_dispersion(uneven, balance, figures / "dispersion_score.png", max(shared, key=int))
    if (data / "dependencies.json").exists():
        example = load("one_class_example")
        draw_class_balance_estimates(read_rows(data / "class_balance_subsets.csv"), str(example["images"]), figures / "one_class_estimates.png")
        with (data / "one_class_latent_space.csv").open(newline="") as handle:
            draw_one_class(list(csv.DictReader(handle)), example, figures / "one_class_latent_space.png")
        draw_sample_size(load("sample_size"), figures / "sample_size.png")
        draw_dependencies(load("dependencies"), figures / "calibration_needs.png")
        draw_dimension(load("dimension_by_images"), figures / "intrinsic_dimension.png")
    if (data / "age_realistic/summary.json").exists():
        for model, values in json.loads((data / "age_realistic/summary.json").read_text()).items():
            draw_lines("regression", model, read_rows(data / f"age_realistic/{model.lower()}_predictions.csv"), "realistic", values["subset_size"], figures / "age_realistic_corruptions.png")


def draw_all(output: str | Path) -> None:
    """Draw the figures of every experiment that has saved results."""
    output = Path(output)
    for task in ("classification", "regression"):
        data, figures = output / task / "data", output / task / "figures"
        if not (data / "summary.json").exists():
            continue
        summary = json.loads((data / "summary.json").read_text())
        results = {model: read_rows(data / f"{model.lower()}_predictions.csv") for model in summary}
        size = next(iter(summary.values()))["subset_size"]
        draw_scatter(task, results, size, figures / "fid_vs_performance.png")
        draw_image_count(task, summary, results, figures / "error_by_number_of_images.png")
        write_tables(task, summary, data / "comparison.md")
        for model, rows in results.items():
            name = model.lower()
            draw_latent_space(task, model, read_rows(data / f"{name}_latent_space.csv"), figures / f"{name}_latent_space.png")
            draw_lines(task, model, rows, "artificial", size, figures / f"{name}_artificial_noise.png")
            if task == "classification":
                draw_lines(task, model, rows, "realistic", size, figures / f"{name}_cifar10c.png")
        print(f"figures: {figures}", flush=True)
    folder = output / "calibration"
    if (folder / "data/summary.json").exists():
        draw_calibration(read_rows(folder / "data/subsets.csv"), json.loads((folder / "data/summary.json").read_text()), folder / "figures/calibration_and_test.png")
        print(f"figures: {folder / 'figures'}", flush=True)
    draw_further(output / "further_experiments")
