"""Training and evaluation: the loop, metrics, and checkpoint save/load.

Labels from MedMNIST arrive with a trailing dimension (shape (B, 1)) while the
synthetic dataset yields plain integers; both are flattened to shape (B,) before
the loss, so the same loop handles either.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader

from medimg.config import Config
from medimg.model import freeze_backbone


def build_optimizer(model: nn.Module, learning_rate: float) -> torch.optim.Optimizer:
    """Adam over the parameters that require gradients."""
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.Adam(params, lr=learning_rate)


def _targets(labels: torch.Tensor, device: str) -> torch.Tensor:
    return labels.reshape(-1).long().to(device)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str = "cpu",
) -> float:
    """Run one training epoch and return the mean loss per sample."""
    model.train()
    total_loss = 0.0
    count = 0
    for images, labels in loader:
        images = images.to(device)
        targets = _targets(labels, device)
        optimizer.zero_grad()
        loss = criterion(model(images), targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        count += images.size(0)
    return total_loss / max(count, 1)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str = "cpu",
) -> dict[str, float]:
    """Return mean loss and accuracy over a loader."""
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            targets = _targets(labels, device)
            logits = model(images)
            total_loss += criterion(logits, targets).item() * images.size(0)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            count += images.size(0)
    count = max(count, 1)
    return {"loss": total_loss / count, "accuracy": correct / count}


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Config,
    device: str = "cpu",
    freeze: bool = True,
) -> list[dict[str, float]]:
    """Train for ``config.epochs`` and return per-epoch metrics."""
    if freeze:
        freeze_backbone(model)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, config.learning_rate)

    history: list[dict[str, float]] = []
    for epoch in range(config.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        metrics = evaluate(model, val_loader, criterion, device)
        history.append(
            {
                "epoch": float(epoch + 1),
                "train_loss": train_loss,
                "val_loss": metrics["loss"],
                "val_accuracy": metrics["accuracy"],
            }
        )
    return history


def save_checkpoint(model: nn.Module, path: str) -> None:
    """Save the model's weights."""
    torch.save(model.state_dict(), path)


def load_checkpoint(model: nn.Module, path: str, device: str = "cpu") -> nn.Module:
    """Load weights into ``model`` in place and return it."""
    model.load_state_dict(torch.load(path, map_location=device))
    return model
