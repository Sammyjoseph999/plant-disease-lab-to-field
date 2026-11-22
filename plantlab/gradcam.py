"""Grad-CAM (Selvaraju et al. 2017): which parts of the image raised the score of a class."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def last_conv(net: nn.Module) -> nn.Module:
    if hasattr(net, "features"):          # EfficientNet
        return net.features[-1]
    if hasattr(net, "layer4"):            # ResNet
        return net.layer4
    raise ValueError("unknown architecture")


def gradcam(net: nn.Module, x: torch.Tensor, target: int | None = None) -> tuple[np.ndarray, int]:
    """Heat map in [0, 1] at the input's resolution, for `target` (default: predicted class).
    `x` is one normalised image, shape (3, H, W)."""
    net.eval()
    store: dict = {}
    layer = last_conv(net)
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    try:
        x = x.unsqueeze(0).to(next(net.parameters()).device).requires_grad_(True)
        logits = net(x)
        target = int(logits.argmax(1)) if target is None else target
        net.zero_grad()
        logits[0, target].backward()
        weights = store["grad"].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * store["act"]).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
        return cam.detach().cpu().numpy(), target
    finally:
        h1.remove()
        h2.remove()
