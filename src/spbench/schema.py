"""JSONL result schema."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

from spbench.errors import InvalidConfiguration
from spbench.metrics import global_tokens_per_second

SCHEMA_VERSION = 2

REQUIRED_FIELDS: tuple[str, ...] = (
    "run_id",
    "timestamp_utc",
    "git_commit",
    "upstream_commits",
    "environment_id",
    "method",
    "variant",
    "status",
    "error_reason",
    "nodes",
    "world_size",
    "rank",
    "host_id",
    "gpu_model",
    "gpu_memory_mib",
    "verified_transport",
    "ulysses_degree",
    "ring_degree",
    "global_sequence_length",
    "local_sequence_length",
    "batch_size",
    "heads",
    "head_dim",
    "dtype",
    "causal",
    "phase",
    "seed",
    "repeat",
    "iteration",
    "step_seconds",
    "max_rank_step_seconds",
    "global_tokens_per_second",
    "peak_allocated_mib",
    "peak_reserved_mib",
    "device_peak_sampled_mib",
    "compute_active_ms",
    "communication_active_ms",
    "overlap_ms",
    "overlap_fraction",
    "valid_causal_pairs",
    "trace_path",
)

OPTIONAL_FIELDS: tuple[str, ...] = (
    "schema_version",
    "iteration_kind",
    "warmup_iterations",
    "measured_iterations",
    "selected_benchmark_dtype",
    "bf16_native_hardware",
    "bf16_pytorch_supported",
    "sdpa_backend",
    "sdpa_backend_verification",
    "sdpa_backend_operator",
    "sdpa_backend_fallback",
    "rank_aggregation",
    "rank_count",
    "topology",
    "placement",
    "attention_backend",
    "gpu_uuid",
    "correctness_report",
    "local_rank",
)

PROVENANCE_FIELDS: tuple[str, ...] = (
    "source_tree_sha256",
    "config_sha256",
    "dependency_versions",
    "compute_capability",
    "gpu_architecture",
    "torch_version",
    "torch_cuda_build",
    "cuda_runtime_version",
    "cuda_driver_version",
    "nccl_version",
)

MEASUREMENT_FIELDS: tuple[str, ...] = (
    "step_seconds",
    "max_rank_step_seconds",
    "global_tokens_per_second",
    "peak_allocated_mib",
    "peak_reserved_mib",
    "device_peak_sampled_mib",
    "compute_active_ms",
    "communication_active_ms",
    "overlap_ms",
    "overlap_fraction",
    "trace_path",
)

TIMING_FIELDS: tuple[str, ...] = (
    "step_seconds",
    "max_rank_step_seconds",
    "global_tokens_per_second",
    "compute_active_ms",
    "communication_active_ms",
    "overlap_ms",
    "overlap_fraction",
)

MEMORY_FIELDS: tuple[str, ...] = (
    "gpu_memory_mib",
    "gpu_free_mib",
    "peak_allocated_mib",
    "peak_reserved_mib",
    "device_peak_sampled_mib",
)


def empty_record() -> dict[str, Any]:
    record = {field: None for field in REQUIRED_FIELDS}
    record.update({field: None for field in OPTIONAL_FIELDS})
    record.update({field: None for field in PROVENANCE_FIELDS})
    record["schema_version"] = SCHEMA_VERSION
    return record


def validate_record(record: dict[str, Any], *, allow_legacy: bool = True) -> None:
    missing = [field for field in REQUIRED_FIELDS if field not in record]
    if missing:
        raise InvalidConfiguration(f"result record is missing fields: {', '.join(missing)}")
    schema_version = record.get("schema_version")
    if schema_version is None:
        if not allow_legacy:
            raise InvalidConfiguration("new result records must include schema_version")
        schema_version = 1
    if schema_version not in {1, SCHEMA_VERSION}:
        raise InvalidConfiguration(f"unsupported result schema version {schema_version!r}")
    for field in TIMING_FIELDS:
        value = record.get(field)
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not _is_finite_number(value)
        ):
            raise InvalidConfiguration(f"{field} must be a finite number or null")
        if value is not None and value < 0:
            raise InvalidConfiguration(f"{field} cannot be negative")
    for field in MEMORY_FIELDS:
        value = record.get(field)
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not _is_finite_number(value)
        ):
            raise InvalidConfiguration(f"{field} must be a finite number or null")
        if value is not None and value < 0:
            raise InvalidConfiguration(f"{field} cannot be negative")
    if schema_version == SCHEMA_VERSION:
        missing_metadata = [field for field in OPTIONAL_FIELDS if field not in record]
        if missing_metadata:
            raise InvalidConfiguration(
                f"result record is missing schema v2 fields: {', '.join(missing_metadata)}"
            )
    if record.get("origin") == "fixture" and record.get("status") == "success":
        return
    if record.get("status") != "success":
        for field in MEASUREMENT_FIELDS:
            if record.get(field) not in (None,):
                # A failed or blocked row may still name an error. It may not
                # carry timings, memory, or overlap. Zero is not a stand-in.
                raise InvalidConfiguration(
                    f"status {record.get('status')!r} cannot carry measurement field {field}"
                )
    elif schema_version == SCHEMA_VERSION:
        if not record.get("dtype") or record.get("selected_benchmark_dtype") != record.get("dtype"):
            raise InvalidConfiguration("selected benchmark dtype must be present and match the row dtype")
        if record.get("iteration_kind") not in {"warmup", "measured"}:
            raise InvalidConfiguration("successful rows must identify warmup or measured iterations")
        if record.get("method") == "single_gpu_sdpa":
            if not record.get("sdpa_backend") or not record.get("sdpa_backend_operator"):
                raise InvalidConfiguration("successful SDPA rows must name the profiler-verified backend operator")
            if record.get("sdpa_backend_verification") != "aten_dispatch_operator":
                raise InvalidConfiguration("successful SDPA rows must record aten operator verification")
        if record.get("iteration_kind") == "warmup" and any(
            record.get(field) is not None
            for field in ("max_rank_step_seconds", "global_tokens_per_second", "peak_allocated_mib", "peak_reserved_mib")
        ):
            raise InvalidConfiguration("warmup rows may not carry measured throughput or memory")
        if record.get("iteration_kind") == "measured":
            expected_iterations = record.get("measured_iterations")
            iteration = record.get("iteration")
            repeat = record.get("repeat")
            if (
                not isinstance(expected_iterations, int)
                or isinstance(expected_iterations, bool)
                or expected_iterations < 1
            ):
                raise InvalidConfiguration("measured rows must declare a positive measured_iterations count")
            if (
                not isinstance(iteration, int)
                or isinstance(iteration, bool)
                or not 0 <= iteration < expected_iterations
            ):
                raise InvalidConfiguration("measured rows must use an iteration index in the declared range")
            if not isinstance(repeat, int) or isinstance(repeat, bool) or repeat < 0:
                raise InvalidConfiguration("measured rows must declare a non-negative repeat index")
            if not record.get("run_id"):
                raise InvalidConfiguration("measured rows must declare a run_id")
            if record.get("step_seconds") is None:
                raise InvalidConfiguration("measured rows must record a rank step time")
            for field in ("step_seconds", "max_rank_step_seconds"):
                step_value = record.get(field)
                if step_value is not None and step_value <= 0:
                    raise InvalidConfiguration(f"measured {field} must be positive")
            seconds = record.get("max_rank_step_seconds")
            if seconds is None and int(record.get("world_size") or 1) == 1:
                seconds = record.get("step_seconds")
            if seconds is None:
                raise InvalidConfiguration("measured rows must record the maximum rank step time")
            expected = global_tokens_per_second(
                int(record["batch_size"]),
                int(record["global_sequence_length"]),
                seconds,
            )
            actual = record.get("global_tokens_per_second")
            if expected is None or actual is None or not math.isclose(
                float(actual), expected, rel_tol=1e-9, abs_tol=0.0
            ):
                raise InvalidConfiguration("global token throughput does not match the recorded step time")


def _is_finite_number(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def json_scalar(value: Any) -> Any:
    """Return a JSON value. Device UUID objects become strings."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for record in records:
            validate_record(record, allow_legacy=False)
            handle.write(json.dumps(record, allow_nan=False, sort_keys=True))
            handle.write("\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            validate_record(record)
            records.append(record)
    return records
