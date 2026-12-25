"""The classifier: a pretrained backbone with a new, dropout-regularized head.

Transfer learning keeps training cheap on a CPU: the convolutional backbone is a
ResNet-18 pretrained on ImageNet, and only a fresh classification head is learned
(optionally with the backbone frozen). The dropout in the head also doubles as
the source of Monte-Carlo-dropout uncertainty in a later phase.
"""

from __future__ import annotations

from torch import nn


def build_model(
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.3,
    backbone: str = "resnet18",
) -> nn.Module:
    """Build a ResNet-18 with its final layer replaced by dropout + a new linear head.

    ``pretrained`` loads ImageNet weights (downloaded on first use); pass False in
    tests and offline environments to use random weights.
    """
    from torchvision import models

    if backbone != "resnet18":
        raise ValueError(f"unsupported backbone: {backbone}")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")

    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    net = models.resnet18(weights=weights)
    in_features = net.fc.in_features
    net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    return net


def freeze_backbone(model: nn.Module) -> nn.Module:
    """Freeze everything except the classification head, for fast transfer learning."""
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith("fc."))
    return model


def count_trainable_parameters(model: nn.Module) -> int:
    """Number of parameters that will be updated during training."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def has_dropout(model: nn.Module) -> bool:
    """True if the model contains at least one dropout layer."""
    return any(isinstance(m, nn.Dropout) for m in model.modules())
