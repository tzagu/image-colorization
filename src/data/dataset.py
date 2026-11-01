
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.data.preprocess import load_lab_pair


class ColorizationDataset(Dataset):
    """Load colour images as grayscale input and Lab colour targets."""

    def __init__(self, image_paths, image_size=128):
        self.image_paths = [Path(p) for p in image_paths]
        self.image_size = image_size

        if not self.image_paths:
            raise ValueError("No images provided")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        L, ab = load_lab_pair(
            self.image_paths[index],
            image_size=self.image_size,
        )

        return (
            torch.from_numpy(L.copy()),
            torch.from_numpy(ab.copy()),
        )

