"""Plot JSONL experiment results."""

from __future__ import annotations

import argparse

from domain_shift.visualization import plot_result_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Path to a JSONL result file")
    parser.add_argument("--output-dir", default="results/figures")
    args = parser.parse_args()
    for path in plot_result_jsonl(args.input, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()

