import torch

from medimg.data import SyntheticDataset, make_loader
from medimg.model import (
    build_model,
    count_trainable_parameters,
    freeze_backbone,
    has_dropout,
)


def test_forward_output_shape() -> None:
    model = build_model(num_classes=2, pretrained=False)
    model.eval()
    ds = SyntheticDataset(n=4, num_classes=2, image_size=28)
    images, _ = next(iter(make_loader(ds, batch_size=4)))
    with torch.no_grad():
        out = model(images)
    assert out.shape == (4, 2)


def test_head_has_dropout() -> None:
    assert has_dropout(build_model(num_classes=3, pretrained=False))


def test_freeze_backbone_leaves_only_head_trainable() -> None:
    model = build_model(num_classes=2, pretrained=False)
    full = count_trainable_parameters(model)
    freeze_backbone(model)
    frozen = count_trainable_parameters(model)
    assert 0 < frozen < full
    for name, param in model.named_parameters():
        assert param.requires_grad == name.startswith("fc.")


def test_invalid_arguments() -> None:
    import pytest

    with pytest.raises(ValueError):
        build_model(num_classes=2, backbone="vgg16", pretrained=False)
    with pytest.raises(ValueError):
        build_model(num_classes=1, pretrained=False)
