"""Download the datasets and model weights used by the study.

Everything is checked against a published checksum where one exists, and nothing
is downloaded again when the files are already in place.
"""

from __future__ import annotations

import hashlib
import http.client
import shutil
import tarfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from torchvision.datasets import CIFAR10

CIFAR10C_URL = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1"
CIFAR10C_MD5 = "56bf5dcef84df0e2308c6dcbcbbd8499"
CIFAR10C_BYTES = 2_918_471_680
PART_BYTES = 16 << 20
RETRY_SECONDS = 3
CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR10_BYTES = 170_498_071
UTKFACE_URL = "https://www.kaggle.com/api/v1/datasets/download/jangedoo/utkface-new"
UTKFACE_PAGE = "https://www.kaggle.com/datasets/jangedoo/utkface-new"
WEIGHTS_FOLDER = "https://drive.google.com/drive/folders/1uyo9pKfZ4564fBdfSgCNUIb_l91LMmJI?usp=sharing"

# file name -> (Google Drive file id, SHA-256)
WEIGHTS = {
    "Resnet18_CIFAR10_88.88%.pth": ("1UDyvReu3X4HVNL6kmd1icXS8vOhIGlPr", "fdfa34de90a56cf5735d92b0903f7f01ed254f141ebb46caf86ed561c737474d"),
    "resnet10_weights.pth": ("1de2ELw7ZHQ6FuOFb6sbJhbHwwyBg3IXQ", "5fbaede2422635be8761913e77c1952906a37851aa4dea71cd70deeed19e7b0b"),
    "cnn_weights.pth": ("13souwupF7Y2XX0qo7akHxlZG-e0vp9-k", "474b1de575caca89c78390757245a1677078ae4d4a7d66310782ca1a9257b67f"),
    "ann_weights.pth": ("10B5uQoes0Zz4_GbxUj3q0--Vue1TiUrs", "68ef0def50fef151e67ed44e9669da471e4e6b862a0fe587dde74eda9448bc18"),
    "age_regressor_resnet_18_like.pth": ("1k5qiq8_dxVGUNPHrGV0V9r8KzNWccxhb", "5d8fa855340ea9c323b8ba21efcf015f30e62a4e96cac35b62e3021ac04d9892"),
    "age_regressor_resnet_10_like.pth": ("1uS4iQFQsV4vexNJrQnnNcUFOLHLMWXXs", "807985ab61c859b0bd2e810ea6a9dc78a52606d73483e55b39c1ba4540557e3a"),
}


def file_digest(path: Path, algorithm: str) -> str:
    """Return a file's hexadecimal digest without loading it into memory."""
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def _fetch(url: str, target: Path, byte_range: tuple[int, int] | None = None, attempts: int = 8) -> None:
    headers = {"User-Agent": "Mozilla/5.0 (research downloader)"}
    if byte_range:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response, target.open("wb") as handle:
                if byte_range and response.status != 206:
                    raise OSError("server ignored the byte range")
                shutil.copyfileobj(response, handle, 1 << 20)
            if byte_range and target.stat().st_size != byte_range[1] - byte_range[0] + 1:
                raise OSError("incomplete download")
            return
        except (OSError, http.client.HTTPException) as error:
            if attempt == attempts:
                raise OSError(f"{url} could not be downloaded: {error}") from error
            time.sleep(RETRY_SECONDS * attempt)


def download_file(url: str, destination: str | Path, checksum: tuple[str, str] | None = None, size: int | None = None) -> Path:
    """Download ``url`` and verify it. Large files of known ``size`` use six connections and can resume."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and (checksum is None or file_digest(target, checksum[0]) == checksum[1]):
        return target
    print(f"Downloading {target.name}", flush=True)
    partial = target.with_name(target.name + ".part")
    if size is None:
        _fetch(url, partial)
    else:
        folder = target.with_name(target.name + ".parts")
        folder.mkdir(exist_ok=True)
        ranges = [(start, min(start + PART_BYTES, size) - 1) for start in range(0, size, PART_BYTES)]

        def fetch_part(item: tuple[int, tuple[int, int]]) -> Path:
            index, (first, last) = item
            part = folder / f"{index:04d}"
            if not part.exists() or part.stat().st_size != last - first + 1:
                _fetch(url, part, (first, last))
            print(f"  {target.name}: part {index + 1}/{len(ranges)}", flush=True)
            return part

        with ThreadPoolExecutor(6) as pool:
            parts = list(pool.map(fetch_part, enumerate(ranges)))
        with partial.open("wb") as handle:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, handle, 1 << 22)
        shutil.rmtree(folder)
    if checksum and file_digest(partial, checksum[0]) != checksum[1]:
        partial.unlink()
        raise RuntimeError(f"{target.name} did not match its published checksum; please try again")
    partial.replace(target)
    return target


def download_cifar10(root: str | Path) -> Path:
    """Fetch the CIFAR-10 archive (170 MB) to where torchvision expects and unpacks it."""
    root = Path(root)
    if not (root / "cifar-10-batches-py").exists():
        download_file(CIFAR10_URL, root / "cifar-10-python.tar.gz", ("md5", CIFAR10_MD5), CIFAR10_BYTES)
    CIFAR10(root, download=True)
    return root


def download_cifar10c(root: str | Path) -> Path:
    """Return the folder holding the CIFAR-10-C arrays, downloading 2.9 GB if needed."""
    root = Path(root)
    for folder in (root, root / "CIFAR-10-C"):
        if (folder / "labels.npy").exists():
            return folder
    archive = download_file(CIFAR10C_URL, root / "CIFAR-10-C.tar", ("md5", CIFAR10C_MD5), CIFAR10C_BYTES)
    unpacking = root / "unpacking"
    with tarfile.open(archive) as handle:
        handle.extractall(unpacking, filter="data")
    (unpacking / "CIFAR-10-C").replace(root / "CIFAR-10-C")
    unpacking.rmdir()
    archive.unlink()
    return root / "CIFAR-10-C"


def download_utkface(root: str | Path) -> Path:
    """Return the folder holding the UTKFace images, downloading them from Kaggle if needed."""
    root = Path(root)
    if root.exists() and next(root.rglob("*.jpg"), None):
        return root
    archive = root / "utkface-new.zip"
    try:
        download_file(UTKFACE_URL, archive)
        with zipfile.ZipFile(archive) as handle:
            for name in handle.namelist():
                path = Path(name)
                if path.suffix == ".jpg" and path.parts[0] == "UTKFace":
                    target = root / "UTKFace" / path.name
                    target.parent.mkdir(exist_ok=True)
                    with handle.open(name) as source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)
    except (OSError, zipfile.BadZipFile) as error:
        raise RuntimeError(f"UTKFace could not be downloaded automatically. Get it from {UTKFACE_PAGE} and place the UTKFace folder in {root}") from error
    archive.unlink()
    return root


def download_weights(root: str | Path, names: list[str] | None = None) -> Path:
    """Download and verify the trained checkpoints from the project's Google Drive folder."""
    root = Path(root)
    for name in names or WEIGHTS:
        identifier, sha256 = WEIGHTS[name]
        url = f"https://drive.usercontent.google.com/download?id={identifier}&export=download&confirm=t"
        try:
            download_file(url, root / name, ("sha256", sha256))
        except (OSError, RuntimeError) as error:
            raise RuntimeError(f"{name} could not be downloaded. Get it from {WEIGHTS_FOLDER} and place it in {root}") from error
    return root
