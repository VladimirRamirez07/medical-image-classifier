import numpy as np
import torch

from medimg.explain import GradCAM, gradcam, overlay_heatmap
from medimg.model import build_model


def test_gradcam_shape_and_range() -> None:
    torch.manual_seed(0)
    model = build_model(num_classes=2, pretrained=False)
    x = torch.rand(1, 3, 64, 64)
    cam, cls = gradcam(model, x)
    assert cam.shape == (64, 64)
    assert float(cam.min()) >= 0.0
    assert float(cam.max()) <= 1.0 + 1e-6
    assert cls in (0, 1)


def test_gradcam_respects_explicit_target() -> None:
    model = build_model(num_classes=3, pretrained=False)
    x = torch.rand(1, 3, 64, 64)
    _, cls = gradcam(model, x, target_class=2)
    assert cls == 2


def test_gradcam_rejects_batch() -> None:
    import pytest

    model = build_model(num_classes=2, pretrained=False)
    with pytest.raises(ValueError):
        gradcam(model, torch.rand(4, 3, 64, 64))


def test_invalid_layer_name() -> None:
    import pytest

    model = build_model(num_classes=2, pretrained=False)
    with pytest.raises(ValueError):
        GradCAM(model, target_layer="not_a_layer")


def test_overlay_returns_uint8_image() -> None:
    model = build_model(num_classes=2, pretrained=False)
    x = torch.rand(1, 3, 64, 64)
    cam, _ = gradcam(model, x)
    overlay = overlay_heatmap(x[0], cam)
    assert overlay.shape == (64, 64, 3)
    assert overlay.dtype == np.uint8
