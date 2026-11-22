"""Shrink a model for a phone: Core ML at 16-bit, 8-bit or 4-bit weights, plus timing helpers."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn


def size_mb(path: str | Path) -> float:
    """Size on disk of a file or a directory bundle (an .mlpackage is a directory)."""
    p = Path(path)
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
    return sum(f.stat().st_size for f in files) / 1e6


def median_latency_ms(fn: Callable[[], object], warmup: int = 10, runs: int = 100) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def to_coreml(net: nn.Module, weights: str = "fp16", size: int = 224):
    """Convert to a Core ML program. weights: 'fp16' (16-bit), 'int8' (8-bit linear
    quantisation of weights), 'palette4' (4-bit k-means palettisation, one 16-value palette
    per weight tensor), or 'palette4_grouped' (one palette per group of 16 output channels;
    needs iOS 18). Activations stay 16-bit in all of them."""
    import coremltools as ct
    from coremltools.optimize.coreml import (OpLinearQuantizerConfig, OpPalettizerConfig, OptimizationConfig,
                                             linear_quantize_weights, palettize_weights)

    example = torch.randn(1, 3, size, size)
    traced = torch.jit.trace(net.cpu().eval(), example)
    model = ct.convert(traced, inputs=[ct.TensorType(name="image", shape=example.shape)],
                       outputs=[ct.TensorType(name="logits")], convert_to="mlprogram",
                       compute_precision=ct.precision.FLOAT16,
                       minimum_deployment_target=ct.target.iOS18 if weights == "palette4_grouped" else ct.target.iOS16)
    if weights == "int8":
        model = linear_quantize_weights(model, OptimizationConfig(
            global_config=OpLinearQuantizerConfig(mode="linear_symmetric")))
    elif weights == "palette4":
        model = palettize_weights(model, OptimizationConfig(
            global_config=OpPalettizerConfig(mode="kmeans", nbits=4)))
    elif weights == "palette4_grouped":
        model = palettize_weights(model, OptimizationConfig(global_config=OpPalettizerConfig(
            mode="kmeans", nbits=4, granularity="per_grouped_channel", group_size=16)))
    elif weights != "fp16":
        raise ValueError(weights)
    return model


def coreml_logits(model, batch: torch.Tensor) -> np.ndarray:
    """Run a Core ML model one image at a time (the model has a fixed batch of 1)."""
    return np.concatenate([model.predict({"image": x[None].numpy()})["logits"] for x in batch])
