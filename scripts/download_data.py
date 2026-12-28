"""Download supported datasets without downloading model checkpoints."""

from __future__ import annotations

import argparse

from domain_shift.data.download import download_cifar10c, download_utkface


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["cifar10c", "utkface"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--url")
    args = parser.parse_args()
    if args.dataset == "cifar10c":
        print(download_cifar10c(args.root))
    else:
        print(download_utkface(args.root, args.url))


if __name__ == "__main__":
    main()

