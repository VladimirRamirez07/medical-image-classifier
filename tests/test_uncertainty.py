import torch
from torch import nn

from medimg.model import build_model
from medimg.uncertainty import (
    expected_calibration_error,
    fit_temperature,
    mc_dropout_predict,
    predictive_entropy,
    softmax_probs,
    temperature_scale,
)


def test_entropy_bounds() -> None:
    uniform = torch.tensor([[0.5, 0.5]])
    confident = torch.tensor([[1.0, 0.0]])
    assert predictive_entropy(uniform).item() > predictive_entropy(confident).item()
    assert predictive_entropy(confident).item() >= 0.0


def test_temperature_scale_validates() -> None:
    import pytest

    with pytest.raises(ValueError):
        temperature_scale(torch.randn(2, 2), 0.0)


def test_fit_temperature_reduces_nll_on_overconfident_logits() -> None:
    torch.manual_seed(0)
    logits = torch.randn(200, 2) * 5.0
    labels = (logits[:, 1] + torch.randn(200) > 0).long()
    criterion = nn.CrossEntropyLoss()
    before = criterion(logits, labels).item()
    temperature = fit_temperature(logits, labels)
    after = criterion(temperature_scale(logits, temperature), labels).item()
    assert temperature > 0
    assert after <= before + 1e-6


def test_ece_degenerate_cases() -> None:
    labels = torch.tensor([0, 1, 1, 0])
    one_hot = torch.nn.functional.one_hot(labels, 2).float()
    assert expected_calibration_error(one_hot, labels) == 0.0
    assert expected_calibration_error(one_hot, 1 - labels) == 1.0


def test_ece_in_unit_interval() -> None:
    torch.manual_seed(1)
    probs = softmax_probs(torch.randn(50, 3))
    labels = torch.randint(0, 3, (50,))
    ece = expected_calibration_error(probs, labels)
    assert 0.0 <= ece <= 1.0


def test_mc_dropout_shapes_and_restores_mode() -> None:
    model = build_model(num_classes=2, pretrained=False, dropout=0.5)
    model.eval()
    x = torch.rand(4, 3, 28, 28)
    mean, entropy = mc_dropout_predict(model, x, passes=8)
    assert mean.shape == (4, 2)
    assert entropy.shape == (4,)
    assert bool((entropy >= 0).all())
    assert model.training is False  # mode restored
