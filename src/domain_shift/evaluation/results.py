"""Append-only JSONL/CSV result management."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


class ResultWriter:
    """Write one record per evaluated domain without overwriting prior runs."""

    def __init__(self, output_dir: str | Path, stem: str = "results") -> None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = output / f"{stem}.jsonl"
        self.csv_path = output / f"{stem}.csv"

    def append(self, record: dict[str, Any]) -> None:
        with self.jsonl_path.open("a") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
        flat = {key: value for key, value in record.items() if isinstance(value, (str, int, float, bool)) or value is None}
        exists = self.csv_path.exists()
        if exists:
            with self.csv_path.open(newline="") as handle:
                fieldnames = next(csv.reader(handle))
            with self.csv_path.open("a", newline="") as handle:
                csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore").writerow(flat)
        else:
            with self.csv_path.open("a", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=sorted(flat))
                writer.writeheader()
                writer.writerow(flat)
