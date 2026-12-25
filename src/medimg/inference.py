"""Single-image inference: prediction, confidence, uncertainty and Grad-CAM.

This ties the pieces together for one uploaded image: a calibrated point
prediction, a Monte-Carlo-dropout estimate of uncertainty, and a Grad-CAM
overlay showing where the model looked. The overlay is returned as a base64 PNG
so it can go straight into a web response.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import torch
from PIL import Image

from medimg.config import Config
from medimg.data import build_transform
from medimg.explain import gradcam, overlay_heatmap
from medimg.model import build_model
from medimg.training import load_checkpoint
from medimg.uncertainty import (
    mc_dropout_predict,
    softmax_probs,
    temperature_scale,
)


def load_model(
    checkpoint_path: str, config: Config, device: str = "cpu", pretrained: bool = False
) -> torch.nn.Module:
    """Build the model and load trained weights from a checkpoint."""
    model = build_model(config.num_classes, pretrained=pretrained, dropout=config.dropout)
    load_checkpoint(model, checkpoint_path, device)
    model.to(device).eval()
    return model


def label_names(config: Config) -> list[str]:
    """Human-readable class names from MedMNIST metadata, or numeric fallbacks."""
    try:
        from medmnist import INFO

        info = INFO.get(config.dataset)
        if info:
            labels = info["label"]
            return [labels[str(i)] for i in range(len(labels))]
    except Exception:
        pass
    return [str(i) for i in range(config.num_classes)]


def _png_base64(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def predict(
    model: torch.nn.Module,
    image: Image.Image,
    config: Config,
    mc_passes: int = 20,
    temperature: float = 1.0,
    device: str = "cpu",
    labels: list[str] | None = None,
) -> dict:
    """Classify one PIL image and return prediction, uncertainty and a heatmap."""
    transform = build_transform(config.image_size)
    tensor = transform(image).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = softmax_probs(temperature_scale(logits, temperature))[0]

    _, entropy = mc_dropout_predict(model, tensor, passes=mc_passes)

    predicted = int(probs.argmax().item())
    names = labels or label_names(config)

    cam, _ = gradcam(model, tensor, target_class=predicted)
    overlay = overlay_heatmap(tensor[0].cpu(), cam)

    def name_of(i: int) -> str:
        return names[i] if i < len(names) else str(i)

    return {
        "predicted_class": predicted,
        "label": name_of(predicted),
        "confidence": float(probs.max().item()),
        "entropy": float(entropy[0].item()),
        "probabilities": {name_of(i): float(probs[i]) for i in range(len(probs))},
        "overlay_png_base64": _png_base64(overlay),
    }
