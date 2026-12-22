"""Paper tables from measured rows and analytical models.

Measured summaries use origin=measured and status=success only. Analytical
FLOP, byte, and pair counts are labeled separately and are never written as
GPU timings.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, pstdev
from typing import Any, Iterable

from spbench.metrics import percentile
from spbench.schema import read_jsonl
from spbench.work_model import (
    achieved_tflops,
    causal_attention_flops,
    communication_bytes,
    contiguous_rank_pairs,
    imbalance_ratios,
    query_owned_pairs,
    ring_forward_kv_elements,
    ulysses_communication_elements,
)

# NVIDIA Tesla T4 datasheet: 65 FP16 Tensor TFLOPS. This is an advertised peak,
# not a measurement from this project.
T4_FP16_TENSOR_TFLOPS = 65.0


def _finite(values: Iterable[float]) -> list[float]:
    return [float(value) for value in values if value is not None and math.isfinite(float(value))]


def load_jsonl_tree(root: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(root).rglob("*.jsonl")):
        rows.extend(read_jsonl(path))
    return rows


def measured_success_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get("origin") == "measured"
        and row.get("status") == "success"
        and row.get("iteration_kind") in (None, "measured")
        and row.get("global_tokens_per_second") is not None
    ]


def _repeat_medians(rows: list[dict[str, Any]], field: str) -> list[float]:
    by_repeat: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        value = row.get(field)
        if value is None:
            continue
        by_repeat[int(row.get("repeat") or 0)].append(float(value))
    return [median(values) for _, values in sorted(by_repeat.items()) if values]


def summarize_configuration(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """One phase and length. Independent repeats are summarized first, then combined."""

    if not rows:
        raise ValueError("no measured rows")
    sample = rows[0]
    repeat_tps = _repeat_medians(rows, "global_tokens_per_second")
    repeat_steps = _repeat_medians(rows, "max_rank_step_seconds") or _repeat_medians(rows, "step_seconds")
    pooled_tps = _finite(row["global_tokens_per_second"] for row in rows)
    allocated = _finite(row.get("peak_allocated_mib") for row in rows)
    reserved = _finite(row.get("peak_reserved_mib") for row in rows)
    step_seconds = median(repeat_steps) if repeat_steps else None
    flops = causal_attention_flops(
        int(sample.get("batch_size") or 1),
        int(sample["heads"]),
        int(sample["global_sequence_length"]),
        int(sample["head_dim"]),
        str(sample["phase"]),
    )
    tflops = achieved_tflops(flops, step_seconds) if step_seconds else None
    across_cv = None
    if len(repeat_tps) >= 2 and median(repeat_tps) != 0:
        across_cv = pstdev(repeat_tps) / (sum(repeat_tps) / len(repeat_tps))
    return {
        "origin": "measured",
        "method": sample.get("method"),
        "phase": sample["phase"],
        "global_sequence_length": int(sample["global_sequence_length"]),
        "dtype": sample.get("dtype"),
        "world_size": sample.get("world_size"),
        "gpu_model": sample.get("gpu_model"),
        "torch_version": sample.get("torch_version"),
        "git_commit": sample.get("git_commit"),
        "sdpa_backend": sample.get("sdpa_backend"),
        "sdpa_backend_operator": sample.get("sdpa_backend_operator"),
        "independent_repeats": len(repeat_tps),
        "measured_rows": len(rows),
        "repeat_median_tokens_per_second": repeat_tps,
        "across_repeat_median_tokens_per_second": median(repeat_tps) if repeat_tps else None,
        "across_repeat_min_tokens_per_second": min(repeat_tps) if repeat_tps else None,
        "across_repeat_max_tokens_per_second": max(repeat_tps) if repeat_tps else None,
        "across_repeat_cv": across_cv,
        "pooled_median_tokens_per_second": median(pooled_tps) if pooled_tps else None,
        "pooled_p25_tokens_per_second": percentile(pooled_tps, 0.25),
        "pooled_p75_tokens_per_second": percentile(pooled_tps, 0.75),
        "across_repeat_median_step_seconds": step_seconds,
        "peak_allocated_mib": median(allocated) if allocated else None,
        "peak_reserved_mib": median(reserved) if reserved else None,
        "analytical_causal_flops": flops,
        "analytical_achieved_tflops": tflops,
        "analytical_t4_fp16_tensor_peak_tflops": T4_FP16_TENSOR_TFLOPS,
        "analytical_peak_fraction": (tflops / T4_FP16_TENSOR_TFLOPS) if tflops is not None else None,
        "note": (
            "Throughput is measured. FLOPs, achieved TFLOP/s, and the T4 peak fraction "
            "are derived from the measured step time and the causal FLOP convention."
        ),
    }


def summarize_measured_grid(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in measured_success_rows(rows):
        key = (
            row.get("method"),
            row.get("phase"),
            int(row["global_sequence_length"]),
            row.get("world_size"),
            row.get("dtype"),
        )
        groups[key].append(row)
    summaries = [summarize_configuration(group) for _, group in sorted(groups.items(), key=lambda item: item[0])]
    return summaries


def scaling_table(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Length-to-length ratios. A step-time ratio near 1 means the run is overhead-bound."""

    by_phase: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in summaries:
        by_phase[(row.get("method"), row.get("phase"), row.get("world_size"), row.get("dtype"))].append(row)
    table = []
    for key, group in by_phase.items():
        ordered = sorted(group, key=lambda item: item["global_sequence_length"])
        for previous, current in zip(ordered, ordered[1:]):
            prev_step = previous.get("across_repeat_median_step_seconds")
            curr_step = current.get("across_repeat_median_step_seconds")
            prev_mem = previous.get("peak_allocated_mib")
            curr_mem = current.get("peak_allocated_mib")
            table.append(
                {
                    "method": key[0],
                    "phase": key[1],
                    "world_size": key[2],
                    "dtype": key[3],
                    "from_length": previous["global_sequence_length"],
                    "to_length": current["global_sequence_length"],
                    "length_ratio": current["global_sequence_length"] / previous["global_sequence_length"],
                    "step_time_ratio": (curr_step / prev_step) if prev_step and curr_step else None,
                    "throughput_ratio": (
                        current["across_repeat_median_tokens_per_second"]
                        / previous["across_repeat_median_tokens_per_second"]
                        if previous.get("across_repeat_median_tokens_per_second")
                        else None
                    ),
                    "allocated_memory_ratio": (curr_mem / prev_mem) if prev_mem and curr_mem else None,
                    "origin": "derived_from_measured",
                }
            )
    return table


def analytical_cost_table(
    sequence_lengths: list[int],
    *,
    heads: int = 32,
    head_dim: int = 64,
    world_size: int = 2,
    dtype: str = "fp16",
    batch_size: int = 1,
) -> list[dict[str, Any]]:
    rows = []
    for length in sequence_lengths:
        ulysses_pairs = [query_owned_pairs(length, world_size, rank, "ulysses") for rank in range(world_size)]
        ring_pairs = contiguous_rank_pairs(length, world_size)
        zigzag_pairs = [query_owned_pairs(length, world_size, rank, "zigzag") for rank in range(world_size)]
        ulysses_elems = ulysses_communication_elements(length, heads, head_dim, world_size, qkv_tensors=4)
        ring_elems = ring_forward_kv_elements(length, heads, head_dim, world_size)
        rows.append(
            {
                "origin": "analytical",
                "sequence_length": length,
                "world_size": world_size,
                "dtype": dtype,
                "forward_causal_flops": causal_attention_flops(batch_size, heads, length, head_dim, "forward"),
                "ulysses_pairs_per_rank_per_head": ulysses_pairs,
                "ulysses_imbalance": imbalance_ratios([float(value) for value in ulysses_pairs]),
                "ring_contiguous_pairs": ring_pairs,
                "ring_contiguous_imbalance": imbalance_ratios([float(value) for value in ring_pairs]),
                "ring_zigzag_pairs": zigzag_pairs,
                "ring_zigzag_imbalance": imbalance_ratios([float(value) for value in zigzag_pairs]),
                "ulysses_forward_alltoall_elements_per_rank": ulysses_elems,
                "ulysses_forward_alltoall_bytes_per_rank": communication_bytes(ulysses_elems, dtype),
                "ring_forward_kv_elements_per_rank": ring_elems,
                "ring_forward_kv_bytes_per_rank": communication_bytes(ring_elems, dtype),
            }
        )
    return rows


def compare_correctness_errors(
    single_gpu_rows: list[dict[str, Any]],
    distributed_reports: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Match FP16 errors at the same length. Equal errors support the same local kernel."""

    single = {int(row["length"]): row for row in single_gpu_rows if row.get("status") == "compared"}
    matched = []
    for report in distributed_reports:
        length = int(report["global_sequence_length"])
        baseline = single.get(length)
        if baseline is None:
            continue
        matched.append(
            {
                "sequence_length": length,
                "single_gpu_output_max_abs": baseline.get("forward_max_abs"),
                "distributed_output_max_abs": (report.get("output") or {}).get("max_abs"),
                "single_gpu_dq_max_abs": ((baseline.get("gradient_errors") or {}).get("dQ") or {}).get("max_abs"),
                "distributed_dq_max_abs": (report.get("dQ") or {}).get("max_abs"),
                "output_max_abs_equal": baseline.get("forward_max_abs")
                == (report.get("output") or {}).get("max_abs"),
                "origin": "measured_correctness",
            }
        )
    return matched


def write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
