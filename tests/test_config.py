import pytest

from medimg.config import Config, select_device


def test_defaults() -> None:
    c = Config()
    assert c.dataset == "pneumoniamnist"
    assert c.num_classes == 2
    assert c.image_size == 64


def test_overrides() -> None:
    c = Config(dataset="dermamnist", num_classes=7, epochs=1)
    assert c.num_classes == 7
    assert c.epochs == 1


def test_validation() -> None:
    with pytest.raises(ValueError):
        Config(num_classes=1)
    with pytest.raises(ValueError):
        Config(image_size=4)
    with pytest.raises(ValueError):
        Config(dropout=1.0)


def test_select_device_returns_cpu_or_cuda() -> None:
    assert select_device() in {"cpu", "cuda"}
    assert select_device(prefer_gpu=False) == "cpu"
