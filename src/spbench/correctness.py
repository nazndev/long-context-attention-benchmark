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


def assemble_bshd(
    chunks: list[torch.Tensor],
    positions: list[list[int]],
    length: int,
) -> torch.Tensor:
    """Put local BSHD chunks back into global token order."""

    if len(chunks) != len(positions) or not chunks:
        raise ValueError("each rank needs one chunk and one position list")
    batch, _local, heads, dim = chunks[0].shape
    assembled = torch.zeros(batch, length, heads, dim, dtype=chunks[0].dtype)
    filled = torch.zeros(length, dtype=torch.bool)
    for chunk, indexes in zip(chunks, positions):
        if chunk.ndim != 4 or chunk.shape[0] != batch or chunk.shape[2:] != (heads, dim):
            raise ValueError(f"invalid local shape {tuple(chunk.shape)}")
        if chunk.shape[1] != len(indexes):
            raise ValueError("local sequence length does not match the position list")
        if not finite_tensor(chunk):
            raise ValueError("local chunk contains a non-finite value")
        for slot, global_index in enumerate(indexes):
            if not 0 <= int(global_index) < length:
                raise ValueError(f"position {global_index} is outside 0..{length - 1}")
            if filled[int(global_index)]:
                raise ValueError(f"position {global_index} was written twice")
            assembled[:, int(global_index)] = chunk[:, slot]
            filled[int(global_index)] = True
    if not bool(filled.all().item()):
        raise ValueError("global token order is missing at least one position")
    return assembled


def compare_tensors(actual: torch.Tensor, expected: torch.Tensor, tolerance: float) -> dict[str, Any]:
    """Record absolute and relative error. The tolerance is evidence, not a substitute for the error."""

    if actual.shape != expected.shape:
        return {
            "shape_ok": False,
            "finite": False,
            "max_abs": None,
            "relative_l2": None,
            "tolerance": tolerance,
            "within_tolerance": False,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
        }
    finite = finite_tensor(actual) and finite_tensor(expected)
    if not finite:
        return {
            "shape_ok": True,
            "finite": False,
            "max_abs": None,
            "relative_l2": None,
            "tolerance": tolerance,
            "within_tolerance": False,
        }
    absolute = max_abs_error(actual, expected)
    relative = relative_l2(actual, expected)
    return {
        "shape_ok": True,
        "finite": True,
        "max_abs": absolute,
        "relative_l2": relative,
        "tolerance": tolerance,
        "within_tolerance": math.isfinite(absolute) and absolute <= tolerance,
    }


def causal_reference_ignores_future_keys(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """A future key change must not change an earlier query's reference output."""

    from spbench.attention_math import reference_attention_for_length

    baseline = reference_attention_for_length(query, key, value, causal=True)
    changed_key = key.clone()
    changed_key[:, -1] = changed_key[:, -1] + 10
    changed = reference_attention_for_length(query, changed_key, value, causal=True)
    if query.shape[1] < 2:
        raise ValueError("causal check needs at least two tokens")
    earlier = max_abs_error(changed[:, :-1], baseline[:, :-1])
    return earlier == 0.0


def optimizer_step_changes_parameter() -> bool:
    """One AdamW step on a tensor with a real gradient must change the parameter."""

    parameter = torch.nn.Parameter(torch.ones(4))
    optimizer = torch.optim.AdamW([parameter], lr=0.1)
    loss = parameter.square().sum()
    loss.backward()
    before = parameter.detach().clone()
    optimizer.step()
    return not torch.equal(before, parameter.detach())


def evidence_problem(
    report: dict[str, Any],
    *,
    method: str,
    variant: str,
    world_size: int,
    sequence_length: int,
    dtype: str,
    placement: str,
    phase: str,
) -> str | None:
    """Return a reason to reject a correctness report, or None when it authorizes timing."""

    if report.get("diagnostic") is True or report.get("origin") == "diagnostic":
        return "diagnostic smoke is not research correctness evidence"
    if report.get("status") != "success":
        return f"correctness status is {report.get('status')}"
    expected = {
        "method": method,
        "variant": variant,
        "world_size": world_size,
        "global_sequence_length": sequence_length,
        "dtype": dtype,
        "placement": placement,
    }
    for field, value in expected.items():
        if report.get(field) != value:
            return f"correctness {field} is {report.get(field)!r}, expected {value!r}"
    evidence_phase = report.get("phase")
    if evidence_phase == phase:
        pass
    elif evidence_phase == "forward_backward" and phase == "forward":
        pass
    else:
        return f"correctness phase {evidence_phase} does not cover {phase}"
    for field in ("output", "dQ", "dK", "dV"):
        item = report.get(field)
        if not isinstance(item, dict) or not item.get("finite") or not item.get("shape_ok"):
            return f"correctness {field} is missing a finite shape-checked comparison"
        if not item.get("within_tolerance"):
            return f"correctness {field} exceeds the recorded tolerance"
    if report.get("causal_check") != "pass":
        return "correctness causal check did not pass"
    if report.get("optimizer_step_changed_parameter") is not True:
        return "correctness optimizer step did not change a parameter"
    return None


def matching_evidence(directory: str, **expected: Any) -> tuple[dict[str, Any], str] | None:
    """Find a successful report that matches this case. Non-matching files are ignored."""

    import json
    from pathlib import Path

    root = Path(directory)
    if not root.is_dir():
        return None
    for path in sorted(root.glob("*.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not isinstance(report, dict):
            continue
        if evidence_problem(report, **expected) is None:
            return report, str(path)
    return None
