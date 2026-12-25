"""Uncertainty and calibration.

A prediction is only useful with a sense of how much to trust it. This module
provides predictive entropy (how spread out the probabilities are), temperature
scaling (post-hoc calibration of over/under-confident probabilities), Monte-Carlo
dropout (sampling the model with dropout left on to estimate epistemic
uncertainty), and the expected calibration error (ECE) to measure calibration.
"""

from __future__ import annotations

import torch
from torch import nn

EPS = 1e-12


def softmax_probs(logits: torch.Tensor) -> torch.Tensor:
    """Convert logits to class probabilities."""
    return torch.softmax(logits, dim=1)


def predictive_entropy(probs: torch.Tensor) -> torch.Tensor:
    """Per-sample entropy of the probability vectors (higher = less certain)."""
    return -(probs * (probs + EPS).log()).sum(dim=1)


def temperature_scale(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Divide logits by a temperature (T > 1 softens, T < 1 sharpens)."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return logits / temperature


def fit_temperature(
    logits: torch.Tensor,
    labels: torch.Tensor,
    lr: float = 0.01,
    max_iter: int = 200,
) -> float:
    """Find the temperature that minimizes NLL on held-out logits (Guo et al.)."""
    logits = logits.detach()
    targets = labels.reshape(-1).long()
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.Adam([log_t], lr=lr)
    criterion = nn.CrossEntropyLoss()
    for _ in range(max_iter):
        optimizer.zero_grad()
        loss = criterion(logits / log_t.exp(), targets)
        loss.backward()
        optimizer.step()
    return float(log_t.exp().item())


def enable_dropout(model: nn.Module) -> nn.Module:
    """Put only the dropout layers into training mode (for MC-dropout)."""
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()
    return model


def mc_dropout_predict(
    model: nn.Module, inputs: torch.Tensor, passes: int = 20
) -> tuple[torch.Tensor, torch.Tensor]:
    """Average probabilities over several dropout-enabled passes, with entropy.

    Returns (mean_probs, predictive_entropy). The spread across passes reflects
    the model's epistemic uncertainty.
    """
    if passes < 1:
        raise ValueError("passes must be at least 1")
    was_training = model.training
    model.eval()
    enable_dropout(model)
    samples = []
    with torch.no_grad():
        for _ in range(passes):
            samples.append(softmax_probs(model(inputs)))
    model.train(was_training)
    mean_probs = torch.stack(samples).mean(dim=0)
    return mean_probs, predictive_entropy(mean_probs)


def expected_calibration_error(
    probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 10
) -> float:
    """Expected calibration error: gap between confidence and accuracy, binned."""
    targets = labels.reshape(-1)
    confidence, prediction = probs.max(dim=1)
    correct = (prediction == targets).float()
    edges = torch.linspace(0.0, 1.0, n_bins + 1)
    total = len(targets)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidence > edges[i]) & (confidence <= edges[i + 1])
        if in_bin.any():
            weight = in_bin.float().sum().item() / total
            gap = abs(correct[in_bin].mean().item() - confidence[in_bin].mean().item())
            ece += weight * gap
    return ece
