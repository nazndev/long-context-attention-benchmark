"""Numerical comparison helpers. CUDA adapter execution is a server step."""

from __future__ import annotations

import math
from typing import Any

import torch


def finite_tensor(tensor: torch.Tensor) -> bool:
    return bool(torch.isfinite(tensor).all().item())


def max_abs_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    if actual.shape != expected.shape:
        raise ValueError(f"shape mismatch {tuple(actual.shape)} vs {tuple(expected.shape)}")
    delta = (actual.float() - expected.float()).abs()
    if not finite_tensor(delta):
        return math.inf
    return float(delta.max().item())


def relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    if actual.shape != expected.shape:
        raise ValueError(f"shape mismatch {tuple(actual.shape)} vs {tuple(expected.shape)}")
    delta = actual.float() - expected.float()
    denominator = expected.float().norm().item()
    numerator = delta.norm().item()
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        return math.inf
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else math.inf
    return float(numerator / denominator)


def cuda_adapter_status() -> dict[str, Any]:
    """Report whether an upstream CUDA adapter can be checked in this process."""

    import torch as torch_module

    if not torch_module.cuda.is_available():
        return {
            "status": "BLOCKED",
            "reason": "CUDA is not available. CPU schedule checks are not upstream CUDA results.",
        }
    return {
        "status": "NOT_RUN",
        "reason": "CUDA is visible. Run the server notebook correctness cells before timing.",
    }
