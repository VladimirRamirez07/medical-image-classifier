"""Grad-CAM explainability: where the model looked to make its prediction.

Grad-CAM weights a convolutional layer's activation maps by the gradient of the
target class score, giving a coarse heat map over the input. For small medical
images a mid-level layer (``layer3`` by default) keeps enough spatial resolution
to be informative; the map is upsampled and can be overlaid on the image.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

EPS = 1e-12


class GradCAM:
    """Grad-CAM for a named layer of a ResNet-style model."""

    def __init__(self, model: nn.Module, target_layer: str = "layer3") -> None:
        if not hasattr(model, target_layer):
            raise ValueError(f"model has no layer named {target_layer!r}")
        self.model = model
        self.layer = getattr(model, target_layer)
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            self.layer.register_forward_hook(self._save_activations),
            self.layer.register_full_backward_hook(self._save_gradients),
        ]

    def _save_activations(self, module, inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def remove(self) -> None:
        """Remove the hooks (call when done)."""
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def __call__(
        self, inputs: torch.Tensor, target_class: int | None = None
    ) -> tuple[torch.Tensor, int]:
        """Return (heatmap in [0, 1] sized like the input, target class)."""
        if inputs.dim() != 4 or inputs.size(0) != 1:
            raise ValueError("expected a single image with shape (1, C, H, W)")
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(inputs)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())
        logits[0, target_class].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1))
        cam = cam / (cam.amax() + EPS)
        cam = torch.nn.functional.interpolate(
            cam.unsqueeze(1), size=inputs.shape[-2:], mode="bilinear", align_corners=False
        )
        return cam.squeeze().detach(), target_class


def gradcam(
    model: nn.Module,
    inputs: torch.Tensor,
    target_class: int | None = None,
    target_layer: str = "layer3",
) -> tuple[torch.Tensor, int]:
    """Convenience wrapper: build Grad-CAM, run it once, and clean up the hooks."""
    cam = GradCAM(model, target_layer=target_layer)
    try:
        return cam(inputs, target_class=target_class)
    finally:
        cam.remove()


def overlay_heatmap(
    image: torch.Tensor, cam: torch.Tensor, alpha: float = 0.5, cmap: str = "jet"
) -> np.ndarray:
    """Overlay a heat map on a normalized image, returning an HxWx3 uint8 array."""
    import matplotlib

    from medimg.data import IMAGENET_MEAN, IMAGENET_STD

    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    rgb = (image.detach().cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

    colormap = matplotlib.colormaps[cmap]
    heat = colormap(cam.detach().cpu().numpy())[..., :3]

    blended = (1.0 - alpha) * rgb + alpha * heat
    return (blended.clip(0, 1) * 255).astype(np.uint8)
