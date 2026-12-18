"""Nsight command construction, NVTX ranges, and trace-interval classification.

Synthetic fixtures test the arithmetic. A real Nsight trace is NOT_RUN until a
GPU host captures one. Profile summaries are not throughput rows.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Iterator

from spbench.metrics import overlap_fraction


def nsys_available() -> bool:
    return shutil.which("nsys") is not None


def build_nsys_command(torchrun_command: list[str], output_prefix: str) -> list[str]:
    if not torchrun_command:
        raise ValueError("a torchrun command is required")
    prefix = Path(output_prefix)
    return [
        "nsys",
        "profile",
        "--trace=cuda,nvtx,nccl",
        "--cuda-trace-scope=process-tree",
        f"--output={prefix}",
        "--force-overwrite=true",
        *torchrun_command,
    ]


def overlap_from_device_intervals(
    compute_intervals_ms: list[tuple[float, float]] | None,
    communication_intervals_ms: list[tuple[float, float]] | None,
) -> dict[str, float | None]:
    from spbench.metrics import union_duration_ms

    overlap_ms, fraction = overlap_fraction(compute_intervals_ms, communication_intervals_ms)
    communication_ms = union_duration_ms(communication_intervals_ms)
    compute_ms = union_duration_ms(compute_intervals_ms)
    exposed_ms = None
    if overlap_ms is not None and communication_ms is not None:
        exposed_ms = communication_ms - overlap_ms
    return {
        "compute_active_ms": compute_ms,
        "communication_active_ms": communication_ms,
        "overlap_ms": overlap_ms,
        "overlap_fraction": fraction,
        "exposed_communication_ms": exposed_ms,
    }


def nvtx_range(name: str) -> Iterator[None]:
    """Mark one iteration for Nsight. No-op when CUDA NVTX is unavailable."""

    from contextlib import contextmanager

    @contextmanager
    def _range() -> Iterator[None]:
        import torch

        active = torch.cuda.is_available() and hasattr(torch.cuda, "nvtx")
        if active:
            torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            if active:
                torch.cuda.nvtx.range_pop()

    return _range()


def summarize_synthetic_trace(document: dict[str, Any]) -> dict[str, Any]:
    """Classify per-rank compute and communication intervals.

    ``document["source"]`` is ``synthetic`` in CPU tests. ``nsys`` is accepted
    only when the caller supplies an already exported interval document.
    """

    source = document.get("source")
    if source not in {"synthetic", "nsys"}:
        raise ValueError("trace source must be synthetic or nsys")
    ranks = document.get("ranks")
    if not isinstance(ranks, list) or not ranks:
        raise ValueError("trace document needs at least one rank")
    per_rank = []
    for index, rank in enumerate(ranks):
        compute = _intervals(rank.get("compute"), f"rank {index} compute")
        communication = _intervals(rank.get("communication"), f"rank {index} communication")
        summary = overlap_from_device_intervals(compute, communication)
        summary["rank"] = index
        per_rank.append(summary)
    active = [float(item["compute_active_ms"] or 0.0) for item in per_rank]
    mean = sum(active) / len(active)
    imbalance = 0.0 if mean == 0.0 else (max(active) - min(active)) / mean
    return {
        "source": source,
        "hardware_validated": False,
        "eligible_for_throughput_plot": False,
        "ranks": per_rank,
        "compute_imbalance": imbalance,
    }


def real_trace_classification_status() -> dict[str, str]:
    if not nsys_available():
        return {
            "status": "NOT_RUN",
            "reason": "nsys is not on PATH. Synthetic fixtures exercise the parser only.",
        }
    return {
        "status": "NOT_RUN",
        "reason": "nsys is installed, but this process has no captured CUDA/NCCL trace to classify.",
    }


def _intervals(value: Any, label: str) -> list[tuple[float, float]]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list of [start, end] intervals")
    intervals = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"{label} contains an interval that is not a pair")
        start, end = float(item[0]), float(item[1])
        if end < start:
            raise ValueError(f"{label} has an interval that ends before it starts")
        intervals.append((start, end))
    return intervals
