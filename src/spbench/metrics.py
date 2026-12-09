"""Metric definitions from the project specification."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean, pstdev
from typing import Any


def global_tokens_per_second(batch_size: int, global_sequence_length: int, max_rank_step_seconds: float | None) -> float | None:
    if max_rank_step_seconds is None or max_rank_step_seconds <= 0:
        return None
    return batch_size * global_sequence_length / max_rank_step_seconds


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def median(values: list[float]) -> float | None:
    return percentile(values, 0.5)


def p95(values: list[float]) -> float | None:
    return percentile(values, 0.95)


def _coefficient_of_variation(values: list[float]) -> float | None:
    average = mean(values) if values else 0.0
    if not values or average == 0:
        return None
    return pstdev(values) / average


def _rank_group_key(record: dict[str, Any], index: int) -> tuple[Any, ...]:
    if record.get("run_id") is None:
        return ("unaggregated", index)
    return (
        record.get("run_id"),
        record.get("phase"),
        record.get("repeat"),
        record.get("iteration_kind"),
        record.get("iteration"),
    )


_RANK_CONSISTENCY_FIELDS = (
    "schema_version",
    "method",
    "variant",
    "topology",
    "nodes",
    "world_size",
    "verified_transport",
    "global_sequence_length",
    "phase",
    "dtype",
    "selected_benchmark_dtype",
    "bf16_native_hardware",
    "bf16_pytorch_supported",
    "sdpa_backend",
    "sdpa_backend_verification",
    "sdpa_backend_operator",
    "sdpa_backend_fallback",
    "ulysses_degree",
    "ring_degree",
    "placement",
    "batch_size",
    "heads",
    "head_dim",
    "causal",
    "seed",
    "repeat",
    "iteration_kind",
    "iteration",
    "warmup_iterations",
    "measured_iterations",
    "git_commit",
    "upstream_commits",
    "source_tree_sha256",
    "config_sha256",
    "dependency_versions",
    "torch_version",
    "torch_cuda_build",
    "cuda_runtime_version",
    "cuda_driver_version",
    "nccl_version",
    "gpu_model",
    "gpu_architecture",
    "compute_capability",
    "gpu_memory_mib",
    "environment_id",
)


_COMPARISON_FIELDS = (
    "method",
    "variant",
    "dtype",
    "selected_benchmark_dtype",
    "gpu_model",
    "gpu_memory_mib",
    "gpu_architecture",
    "compute_capability",
    "topology",
    "nodes",
    "world_size",
    "verified_transport",
    "phase",
    "global_sequence_length",
    "sdpa_backend",
    "sdpa_backend_verification",
    "sdpa_backend_operator",
    "sdpa_backend_fallback",
    "ulysses_degree",
    "ring_degree",
    "placement",
    "batch_size",
    "heads",
    "head_dim",
    "causal",
    "seed",
    "git_commit",
    "upstream_commits",
    "source_tree_sha256",
    "config_sha256",
    "dependency_versions",
    "torch_version",
    "torch_cuda_build",
    "cuda_runtime_version",
    "cuda_driver_version",
    "nccl_version",
    "bf16_native_hardware",
    "bf16_pytorch_supported",
    "environment_id",
)


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((key, _freeze(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _valid_integer(value: Any, *, minimum: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def aggregate_rank_records(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collapse complete all-rank iteration rows; withhold incomplete groups."""

    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped[_rank_group_key(record, index)].append(record)

    aggregated: list[dict[str, Any]] = []
    withheld: list[dict[str, Any]] = []
    for group in grouped.values():
        first = group[0]
        world_size_value = first.get("world_size")
        if world_size_value is None:
            if first.get("schema_version") == 2 and first.get("status") == "success":
                withheld.extend(group)
                continue
            row = dict(first)
            row["rank"] = None
            row["rank_aggregation"] = "single_record"
            row["rank_count"] = 1
            aggregated.append(row)
            continue
        if not _valid_integer(world_size_value, minimum=1):
            withheld.extend(group)
            continue
        world_size = world_size_value
        if world_size != len(group):
            withheld.extend(group)
            continue
        rank_values = [record.get("rank") for record in group]
        ranks_valid = all(_valid_integer(rank) for rank in rank_values)
        ranks = [rank for rank in rank_values if _valid_integer(rank)]
        expected_ranks = list(range(world_size))
        consistent = all(
            all(
                _freeze(record.get(field)) == _freeze(first.get(field))
                for field in _RANK_CONSISTENCY_FIELDS
            )
            for record in group[1:]
        )
        if (
            not ranks_valid
            or len(set(ranks)) != len(ranks)
            or sorted(ranks) != expected_ranks
            or any(record.get("status") != "success" for record in group)
            or any(record.get("step_seconds") is None for record in group)
            or not consistent
        ):
            withheld.extend(group)
            continue

        row = dict(first)
        row["rank"] = None
        row["rank_aggregation"] = "complete_all_ranks"
        row["rank_count"] = world_size
        step_times = [float(record["step_seconds"]) for record in group if record.get("step_seconds") is not None]
        if step_times:
            maximum_step = max(step_times)
            row["step_seconds"] = maximum_step
            row["max_rank_step_seconds"] = maximum_step
            row["global_tokens_per_second"] = global_tokens_per_second(
                int(first.get("batch_size") or 1),
                int(first["global_sequence_length"]),
                maximum_step,
            )
        for field in ("peak_allocated_mib", "peak_reserved_mib", "device_peak_sampled_mib"):
            values = [float(record[field]) for record in group if record.get(field) is not None]
            row[field] = max(values) if len(values) == world_size else None
        row["host_id"] = None
        row["valid_causal_pairs"] = None
        aggregated.append(row)
    return aggregated, withheld


def summarize_result_rows(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Summarize complete measured runs; schema-v1 rows remain explicitly legacy."""

    rank_rows, rank_withheld = aggregate_rank_records(records)
    failed_runs = {
        record.get("run_id")
        for record in records
        if record.get("run_id") is not None and record.get("status") != "success"
    }
    withheld = list(rank_withheld)
    rows_by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unidentified: list[dict[str, Any]] = []
    for index, row in enumerate(rank_rows):
        if row.get("status") != "success":
            withheld.append(row)
            continue
        if row.get("run_id") in failed_runs:
            withheld.append(row)
            continue
        if row.get("iteration_kind") == "warmup":
            continue
        if row.get("schema_version") == 2 and row.get("iteration_kind") != "measured":
            withheld.append(row)
            continue
        if row.get("schema_version") != 2 and row.get("iteration_kind") not in (None, "measured"):
            continue
        run_id = row.get("run_id")
        if run_id is None:
            unidentified.append(row)
        else:
            rows_by_run[str(run_id)].append(row)

    runs_by_configuration: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    run_groups = list(rows_by_run.items()) + [
        (f"unidentified-run-{index}", [row]) for index, row in enumerate(unidentified)
    ]
    for run_id, run_rows in run_groups:
        run_id = run_rows[0].get("run_id") or run_id
        versions = {1 if row.get("schema_version") is None else row.get("schema_version") for row in run_rows}
        if len(versions) != 1 or next(iter(versions)) not in {1, 2}:
            withheld.extend(run_rows)
            continue
        schema_version = next(iter(versions))
        if schema_version == 2:
            expected_values = [row.get("measured_iterations") for row in run_rows]
            iterations = [row.get("iteration") for row in run_rows]
            phase_repeat_config = {
                tuple(_freeze(row.get(field)) for field in (*_COMPARISON_FIELDS, "repeat", "warmup_iterations", "measured_iterations"))
                for row in run_rows
            }
            sdpa_metadata_valid = all(
                row.get("method") != "single_gpu_sdpa"
                or (
                    bool(row.get("sdpa_backend"))
                    and row.get("sdpa_backend_verification") == "aten_dispatch_operator"
                    and bool(row.get("sdpa_backend_operator"))
                )
                for row in run_rows
            )
            if (
                not isinstance(run_rows[0].get("run_id"), str)
                or not run_rows[0].get("run_id")
                or not _valid_integer(run_rows[0].get("repeat"))
                or not expected_values
                or any(not _valid_integer(value, minimum=1) for value in expected_values)
                or len(set(expected_values)) != 1
                or any(not _valid_integer(value) for value in iterations)
                or len(set(iterations)) != len(iterations)
                or len(iterations) != expected_values[0]
                or any(value >= expected_values[0] for value in iterations)
                or len(phase_repeat_config) != 1
                or not sdpa_metadata_valid
            ):
                withheld.extend(run_rows)
                continue
        else:
            # Legacy rows lack the v2 completeness contract; retain but label them.
            phase_repeat_config = {
                tuple(_freeze(row.get(field)) for field in _COMPARISON_FIELDS)
                for row in run_rows
            }
            if len(phase_repeat_config) != 1:
                withheld.extend(run_rows)
                continue

        representative = run_rows[0]
        backend = representative.get("sdpa_backend")
        if schema_version == 1 and representative.get("method") == "single_gpu_sdpa" and not backend:
            backend = "unverified_legacy"
        key = tuple(_freeze(representative.get(field)) for field in _COMPARISON_FIELDS)
        key += (
            backend,
            representative.get("sdpa_backend_verification")
            or ("legacy_unverified" if backend == "unverified_legacy" else None),
            schema_version,
        )
        throughputs = [
            float(row["global_tokens_per_second"])
            for row in run_rows
            if row.get("global_tokens_per_second") is not None
        ]
        step_times = [
            float(row["max_rank_step_seconds"] or row["step_seconds"])
            for row in run_rows
            if row.get("max_rank_step_seconds") is not None or row.get("step_seconds") is not None
        ]
        if not throughputs:
            withheld.extend(run_rows)
            continue
        runs_by_configuration[key].append(
            {
                "run_id": run_id,
                "repeat": representative.get("repeat"),
                "schema_version": schema_version,
                "throughput_median": median(throughputs),
                "throughput_p95": p95(throughputs),
                "throughput_q25": percentile(throughputs, 0.25),
                "throughput_q75": percentile(throughputs, 0.75),
                "throughput_cv": _coefficient_of_variation(throughputs),
                "step_median": median(step_times),
                "step_p95": p95(step_times),
                "allocated": max(
                    (float(row["peak_allocated_mib"]) for row in run_rows if row.get("peak_allocated_mib") is not None),
                    default=None,
                ),
                "reserved": max(
                    (float(row["peak_reserved_mib"]) for row in run_rows if row.get("peak_reserved_mib") is not None),
                    default=None,
                ),
                "rows": run_rows,
            }
        )

    summaries: list[dict[str, Any]] = []
    for key, run_summaries in runs_by_configuration.items():
        run_throughputs = [float(run["throughput_median"]) for run in run_summaries]
        run_steps = [
            float(run["step_median"])
            for run in run_summaries
            if run["step_median"] is not None
        ]
        representative = dict(run_summaries[0]["rows"][0])
        backend = representative.get("sdpa_backend")
        backend_verification = representative.get("sdpa_backend_verification")
        if run_summaries[0]["schema_version"] == 1 and representative.get("method") == "single_gpu_sdpa" and not backend:
            backend = "unverified_legacy"
            backend_verification = "legacy_unverified"
        representative["sdpa_backend"] = backend
        representative["sdpa_backend_verification"] = backend_verification
        allocated_values = [
            float(run["allocated"]) for run in run_summaries if run["allocated"] is not None
        ]
        reserved_values = [
            float(run["reserved"]) for run in run_summaries if run["reserved"] is not None
        ]
        representative.update(
            {
                "run_id": None,
                "repeat": None,
                "iteration": None,
                "iteration_kind": "summary",
                "rank": None,
                "rank_count": int(representative.get("world_size") or 1),
                "run_ids": [str(run["run_id"]) for run in run_summaries],
                "repeat_count": len(run_summaries),
                "global_tokens_per_second": median(run_throughputs),
                "global_tokens_per_second_p95": p95(run_throughputs),
                "step_seconds": median(run_steps),
                "step_seconds_p95": p95(run_steps),
                "throughput_cv_across_repeats": _coefficient_of_variation(run_throughputs),
                "throughput_cv_within_runs": median(
                    [float(run["throughput_cv"]) for run in run_summaries if run["throughput_cv"] is not None]
                ),
                "throughput_p25": percentile(run_throughputs, 0.25),
                "throughput_p75": percentile(run_throughputs, 0.75),
                "peak_allocated_mib": median(allocated_values),
                "peak_allocated_mib_p25": percentile(allocated_values, 0.25),
                "peak_allocated_mib_p75": percentile(allocated_values, 0.75),
                "peak_reserved_mib": median(reserved_values),
                "peak_reserved_mib_p25": percentile(reserved_values, 0.25),
                "peak_reserved_mib_p75": percentile(reserved_values, 0.75),
                "variability_basis": (
                    "independent_repeats"
                    if len(run_summaries) > 1
                    else "within_run_iterations_single_repeat"
                ),
                "summary_validation": (
                    "schema_v2_complete" if run_summaries[0]["schema_version"] == 2 else "legacy_unvalidated"
                ),
            }
        )
        if len(run_summaries) == 1:
            only_run = run_summaries[0]
            representative["global_tokens_per_second_p95"] = only_run["throughput_p95"]
            representative["step_seconds_p95"] = only_run["step_p95"]
            representative["throughput_p25"] = only_run["throughput_q25"]
            representative["throughput_p75"] = only_run["throughput_q75"]
        summaries.append(representative)
    return summaries, withheld


def _union(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted((start, end) for start, end in intervals if end > start)
    if not ordered:
        return []
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start > last_end:
            merged.append((start, end))
        else:
            merged[-1] = (last_start, max(last_end, end))
    return merged


def _duration(intervals: list[tuple[float, float]]) -> float:
    return sum(end - start for start, end in intervals)


def _intersection(left: list[tuple[float, float]], right: list[tuple[float, float]]) -> list[tuple[float, float]]:
    result = []
    i = 0
    j = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if end > start:
            result.append((start, end))
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return result


def union_duration_ms(intervals: list[tuple[float, float]] | None) -> float | None:
    if intervals is None:
        return None
    duration = _duration(_union(intervals))
    if duration == 0:
        return None
    return duration


def overlap_fraction(
    compute_intervals_ms: list[tuple[float, float]] | None,
    communication_intervals_ms: list[tuple[float, float]] | None,
) -> tuple[float | None, float | None]:
    """Return (overlap_ms, overlap_fraction).

    Fraction is the duration of the intersection of the unions divided by the
    duration of the communication union. It is null when communication duration
    is zero. Async API calls are not intervals and must not be passed here.
    """

    if communication_intervals_ms is None or compute_intervals_ms is None:
        return None, None
    communication = _union(communication_intervals_ms)
    communication_ms = _duration(communication)
    if communication_ms == 0:
        return None, None
    compute = _union(compute_intervals_ms)
    overlap_ms = _duration(_intersection(compute, communication))
    return overlap_ms, overlap_ms / communication_ms


def scaling_efficiency(
    throughput_p: float | None,
    throughput_reference: float | None,
    gpu_count: int,
    reference_gpu_count: int,
) -> float | None:
    """throughput_P / (throughput_reference * P / reference_gpu_count), fixed global length."""

    if (
        throughput_p is None
        or throughput_reference is None
        or throughput_reference == 0
        or gpu_count < 1
        or reference_gpu_count < 1
    ):
        return None
    return throughput_p / (throughput_reference * gpu_count / reference_gpu_count)


def mib_from_bytes(num_bytes: int | None) -> float | None:
    if num_bytes is None:
        return None
    return num_bytes / (1024 * 1024)
