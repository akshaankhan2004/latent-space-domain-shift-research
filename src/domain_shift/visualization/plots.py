"""Create compact plots from experiment JSONL output."""

from __future__ import annotations

import json
from pathlib import Path


def plot_result_jsonl(input_path: str | Path, output_dir: str | Path) -> list[Path]:
    """Plot every numeric metric against domain from a JSONL result file."""
    import matplotlib.pyplot as plt

    records = [json.loads(line) for line in Path(input_path).read_text().splitlines() if line.strip()]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    domains = [record.get("domain", str(i)) for i, record in enumerate(records)]
    excluded = {"seed", "n_samples"}
    metric_names = sorted({key for record in records for key, value in record.items() if isinstance(value, (int, float)) and key not in excluded})
    paths = []
    for metric in metric_names:
        values = [record.get(metric) for record in records]
        if not any(value is not None for value in values):
            continue
        figure, axis = plt.subplots(figsize=(max(7, len(domains) * 0.8), 4.5))
        axis.plot(range(len(domains)), [float(value) if value is not None else float("nan") for value in values], marker="o")
        axis.set_title(metric.replace("_", " ").title())
        axis.set_xlabel("Domain")
        axis.set_ylabel(metric)
        axis.set_xticks(range(len(domains)), domains, rotation=45, ha="right")
        figure.tight_layout()
        path = output / f"{metric}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(path)
    return paths

