"""Datasets, transforms and loaders.

Real training uses MedMNIST, whose images are converted to 3-channel tensors and
normalized with ImageNet statistics so a pretrained backbone sees inputs in the
distribution it expects. A ``SyntheticDataset`` mirrors that shape with random
data so the test suite and CI never download anything.
"""

from __future__ import annotations

import os

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from medimg.config import Config

#: ImageNet normalization statistics (the pretrained backbone was trained on these).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _to_rgb(image: Image.Image) -> Image.Image:
    """Convert any PIL image to 3-channel RGB (grayscale is replicated)."""
    return image.convert("RGB")


def build_transform(image_size: int = 28):
    """Transform pipeline: force RGB, resize, to tensor, ImageNet-normalize."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Lambda(_to_rgb),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def dataset_num_classes(name: str) -> int:
    """Number of classes for a MedMNIST dataset, read from its static metadata."""
    from medmnist import INFO

    if name not in INFO:
        raise ValueError(f"unknown MedMNIST dataset: {name}")
    return len(INFO[name]["label"])


def load_medmnist(split: str, config: Config, download: bool = True, root: str | None = None):
    """Load a MedMNIST split as a torch Dataset (downloads on first use)."""
    import medmnist
    from medmnist import INFO

    if config.dataset not in INFO:
        raise ValueError(f"unknown MedMNIST dataset: {config.dataset}")
    data_class = getattr(medmnist, INFO[config.dataset]["python_class"])
    transform = build_transform(config.image_size)
    if root is None:
        root = os.path.join(os.getcwd(), "data")
    os.makedirs(root, exist_ok=True)
    return data_class(
        split=split,
        transform=transform,
        download=download,
        size=config.image_size,
        root=root,
    )


class SyntheticDataset(Dataset):
    """Random 3-channel images and integer labels, shaped like a MedMNIST split."""

    def __init__(
        self,
        n: int = 32,
        num_classes: int = 2,
        image_size: int = 28,
        channels: int = 3,
        seed: int = 0,
    ) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.images = torch.rand(n, channels, image_size, image_size, generator=generator)
        self.labels = torch.randint(0, num_classes, (n,), generator=generator)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.images[index], int(self.labels[index])


def make_loader(dataset: Dataset, batch_size: int = 64, shuffle: bool = False) -> DataLoader:
    """Wrap a dataset in a DataLoader."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
