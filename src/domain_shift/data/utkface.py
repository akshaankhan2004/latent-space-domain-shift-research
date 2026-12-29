"""UTKFace age-regression dataset loader."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


# Channel statistics printed by the original ResNet18-like regression notebook.
# The supplied age checkpoints expect inputs normalized with these values.
UTKFACE_MEAN = (0.5912898778915405, 0.452595055103302, 0.3872992694377899)
UTKFACE_STD = (0.22291822731494904, 0.1950097680091858, 0.18890038132667542)


class UTKFaceDataset(Dataset):
    """Read UTKFace filenames of the form ``age_gender_race_timestamp.jpg``."""

    pattern = re.compile(r"^(\d+)_([0-9]+)_([0-9]+)_.+\.(jpg|jpeg|png)$", re.IGNORECASE)

    def __init__(self, root: str | Path, transform=None) -> None:
        self.root = Path(root)
        self.transform = transform
        self.samples = []
        for path in sorted(self.root.rglob("*")):
            match = self.pattern.match(path.name)
            # Some copies of the dataset contain exact duplicates named "... 2.jpg".
            if match and not path.stem.endswith(" 2"):
                self.samples.append((path, float(match.group(1))))
        if not self.samples:
            raise FileNotFoundError(f"No UTKFace-labelled images found under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, age = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        else:
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        return image, torch.tensor(age, dtype=torch.float32)

