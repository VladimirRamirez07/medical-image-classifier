"""Configuration for training and evaluation.

The defaults target a small MedMNIST dataset (PneumoniaMNIST, a binary
chest X-ray task) so the project trains in minutes on a CPU. Everything is
plain data so it can be overridden from the CLI or tests.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Config:
    """Hyper-parameters and dataset settings for a run."""

    dataset: str = "pneumoniamnist"
    image_size: int = 28
    num_classes: int = 2
    batch_size: int = 64
    epochs: int = 5
    learning_rate: float = 1e-3
    dropout: float = 0.3
    seed: int = 42

    def __post_init__(self) -> None:
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if self.image_size < 8:
            raise ValueError("image_size must be at least 8")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


def select_device(prefer_gpu: bool = True) -> str:
    """Return 'cuda' when a GPU is available and wanted, otherwise 'cpu'."""
    import torch

    if prefer_gpu and torch.cuda.is_available():
        return "cuda"
    return "cpu"
