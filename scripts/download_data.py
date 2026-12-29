"""Download the datasets and trained weights without running any experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from domain_shift.data.download import download_cifar10, download_cifar10c, download_utkface, download_weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", nargs="*", default=["weights", "cifar10", "cifar10c", "utkface"], help="weights, cifar10, cifar10c, utkface (default: all)")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--weights-root", type=Path, default=Path("weights"))
    args = parser.parse_args()
    steps = {
        "weights": lambda: download_weights(args.weights_root),
        "cifar10": lambda: download_cifar10(args.data_root / "cifar10"),
        "cifar10c": lambda: download_cifar10c(args.data_root / "cifar10-c"),
        "utkface": lambda: download_utkface(args.data_root / "utkface"),
    }
    for name in args.what:
        if name not in steps:
            parser.error(f"unknown item {name!r}; choose from {', '.join(steps)}")
        print(f"{name}: {steps[name]()}", flush=True)


if __name__ == "__main__":
    main()
