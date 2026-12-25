import torch
from PIL import Image

from medimg.data import (
    SyntheticDataset,
    build_transform,
    dataset_num_classes,
    make_loader,
)


def test_transform_outputs_normalized_rgb_tensor() -> None:
    img = Image.new("L", (16, 16), color=128)  # grayscale input
    transform = build_transform(image_size=28)
    out = transform(img)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (3, 28, 28)
    assert out.dtype == torch.float32


def test_dataset_num_classes_known() -> None:
    assert dataset_num_classes("pneumoniamnist") == 2
    assert dataset_num_classes("dermamnist") == 7


def test_dataset_num_classes_unknown() -> None:
    import pytest

    with pytest.raises(ValueError):
        dataset_num_classes("not-a-dataset")


def test_synthetic_dataset_shapes() -> None:
    ds = SyntheticDataset(n=10, num_classes=3, image_size=28)
    assert len(ds) == 10
    image, label = ds[0]
    assert image.shape == (3, 28, 28)
    assert 0 <= label < 3


def test_make_loader_batches() -> None:
    ds = SyntheticDataset(n=20, num_classes=2, image_size=28)
    loader = make_loader(ds, batch_size=8)
    images, labels = next(iter(loader))
    assert images.shape == (8, 3, 28, 28)
    assert labels.shape == (8,)
