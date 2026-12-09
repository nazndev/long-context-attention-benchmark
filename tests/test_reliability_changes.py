from __future__ import annotations

import contextlib
import json
import os
import signal
import sys
import types
import uuid
from pathlib import Path

import pytest
import torch

from spbench import baseline, hardware
from spbench import distributed_repeats
from spbench.adapters.distflashattn import DistFlashAttnAdapter
from spbench.dependencies import (
    LICENSE_APPROVAL_ENV,
    LICENSE_REFERENCE_ENV,
    distflashattn_license_approval,
    probe_dependencies,
)
from spbench.errors import InvalidConfiguration
from spbench.metrics import aggregate_rank_records, summarize_result_rows
from spbench.schema import empty_record, read_jsonl, validate_record, write_jsonl


class _Cuda:
    def __init__(self, *, available: bool, capability: tuple[int, int] = (7, 5), bf16: bool = True):
        self.available = available
        self.capability = capability
        self.bf16 = bf16

    def is_available(self):
        return self.available

    def device_count(self):
        return 1

    def get_device_properties(self, _index):
        major, minor = self.capability
        return types.SimpleNamespace(
            name="mock GPU",
            major=major,
            minor=minor,
            total_memory=8 * 1024**3,
        )

    def mem_get_info(self, _index):
        return 4 * 1024**3, 8 * 1024**3

    def is_bf16_supported(self):
        return self.bf16

    def device(self, _index):
        return contextlib.nullcontext()


def _mock_torch(*, available: bool, capability: tuple[int, int] = (7, 5), bf16: bool = True):
    return types.SimpleNamespace(
        __version__="mock",
        version=types.SimpleNamespace(cuda="mock-cuda"),
        cuda=_Cuda(available=available, capability=capability, bf16=bf16),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        distributed=types.SimpleNamespace(is_nccl_available=lambda: False),
    )


@pytest.mark.parametrize(
    ("capability", "native"),
    [((7, 5), False), ((8, 0), True), ((8, 9), True), ((9, 0), True)],
)
def test_native_bf16_capability_is_separate_from_pytorch_probe(monkeypatch, capability, native):
    fake_torch = _mock_torch(available=True, capability=capability, bf16=True)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(hardware, "_run", lambda _command: None)

    detected = hardware.detect_hardware()

    assert detected["bf16_native_hardware_by_device"] == [native]
    assert detected["bf16_pytorch_supported_by_device"] == [True]


def test_hardware_detection_handles_unavailable_cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _mock_torch(available=False))
    monkeypatch.setattr(hardware, "_run", lambda _command: None)

    detected = hardware.detect_hardware()

    assert detected["cuda_available"] is False
    assert detected["bf16_native_hardware_by_device"] == []
    assert detected["bf16_pytorch_supported_by_device"] == []


def test_hardware_detection_records_runtime_driver_and_nccl_provenance(monkeypatch):
    fake_torch = _mock_torch(available=True)
    fake_torch.cuda.runtime_version = lambda: 12040
    fake_torch.cuda.nccl = types.SimpleNamespace(version=lambda: (2, 20, 5))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(
        hardware,
        "_run",
        lambda command: "555.42.02" if "--query-gpu=driver_version" in command else None,
    )

    detected = hardware.detect_hardware()

    assert detected["cuda_runtime_version"] == "12040"
    assert detected["cuda_driver_version"] == "555.42.02"
    assert detected["nccl_version"] == "2.20.5"


def test_t4_selects_fp16_even_if_pytorch_reports_bf16_operations(monkeypatch):
    monkeypatch.setattr(
        baseline,
        "detect_hardware",
        lambda: {
            "bf16_native_hardware_by_device": [False],
            "bf16_pytorch_supported_by_device": [True],
            "cuda_available": True,
            "mps_available": False,
            "gpu_names": ["Tesla T4"],
            "compute_capabilities": ["7.5"],
            "gpu_architectures": ["Turing"],
            "gpu_memory_mib": [15360],
            "gpu_free_mib": [14000],
            "torch_version": "mock",
            "torch_cuda_build": "mock",
        },
    )
    monkeypatch.setattr(
        baseline, "_probe_sdpa_backend", lambda _dtype: ("pytorch_sdpa_flash", [])
    )

    support = baseline.detect_baseline_support()

    assert support["dtype"] == "fp16"
    assert support["selected_benchmark_dtype"] == "fp16"
    assert support["bf16_native_hardware"] is False
    assert support["bf16_pytorch_supported"] is True


def _mock_sdpa_probe(monkeypatch, observed_backend):
    active = {"backend": None}
    backend_types = types.SimpleNamespace(
        FLASH_ATTENTION="flash",
        EFFICIENT_ATTENTION="efficient",
        MATH="math",
    )

    @contextlib.contextmanager
    def sdpa_kernel(backends):
        active["backend"] = backends[0]
        yield

    attention_module = types.ModuleType("torch.nn.attention")
    attention_module.SDPBackend = backend_types
    attention_module.sdpa_kernel = sdpa_kernel
    monkeypatch.setitem(sys.modules, "torch.nn.attention", attention_module)
    monkeypatch.setattr(torch, "randn", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(torch, "randn_like", lambda _value: object())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        torch.profiler,
        "profile",
        lambda **_kwargs: contextlib.nullcontext(),
    )
    monkeypatch.setattr(torch.profiler, "ProfilerActivity", types.SimpleNamespace(CPU=1, CUDA=2))
    monkeypatch.setattr(
        torch.nn.functional,
        "scaled_dot_product_attention",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        baseline,
        "_observed_sdpa_operator",
        lambda _profiler: (
            baseline._SDPA_EXPECTED_OPERATORS[
                {
                    "flash": "pytorch_sdpa_flash",
                    "efficient": "pytorch_sdpa_mem_efficient",
                    "math": "pytorch_sdpa_math",
                }[active["backend"]]
            ]
            if active["backend"] == observed_backend
            else None
        ),
    )


def test_sdpa_probe_records_explicit_backend_fallback(monkeypatch):
    _mock_sdpa_probe(monkeypatch, "efficient")

    selected, errors = baseline._probe_sdpa_backend(torch.float16)

    assert selected == "pytorch_sdpa_mem_efficient"
    assert len(errors) == 1
    assert errors[0].startswith("pytorch_sdpa_flash:")


def test_sdpa_probe_selects_profiler_verified_first_backend(monkeypatch):
    _mock_sdpa_probe(monkeypatch, "flash")

    selected, errors = baseline._probe_sdpa_backend(torch.float16)

    assert selected == "pytorch_sdpa_flash"
    assert errors == []


def test_sdpa_probe_fails_when_no_backend_can_be_verified(monkeypatch):
    _mock_sdpa_probe(monkeypatch, None)

    selected, errors = baseline._probe_sdpa_backend(torch.float16)

    assert selected == "unknown"
    assert len(errors) == 3
    assert all("profiler observed no named SDPA operator" in error for error in errors)


def test_sdpa_does_not_accept_an_unverified_backend_name():
    query = torch.zeros(1, 2, 4, 8)

    with pytest.raises(ValueError, match="not a verified scoped backend"):
        baseline._sdpa(query, query, query, "unknown")


def test_unknown_sdpa_backend_is_written_as_blocked(tmp_path):
    support = {
        "status": "backend_unknown",
        "backend": "unknown",
        "backend_verification_scope": None,
        "backend_operator": None,
        "reason": "No profiler-verifiable backend",
        "dtype": "fp16",
        "selected_benchmark_dtype": "fp16",
    }

    returncode = baseline.run_one_length(
        1024,
        tmp_path / "blocked.jsonl",
        {
            "batch_size": 1,
            "num_heads": 1,
            "head_dim": 8,
            "seed": 1,
            "warmup_iterations": 1,
            "measured_iterations": 2,
        },
        support,
        "forward",
        Path("configs/benchmark.yaml"),
    )

    row = read_jsonl(tmp_path / "blocked.jsonl")[0]
    assert returncode == baseline.FAILURE_RETURN_CODE
    assert row["status"] == "blocked"
    assert row["error_reason"] == support["reason"]
    assert row["global_tokens_per_second"] is None


def _measured_row(
    *,
    run_id: str,
    repeat: int,
    iteration: int,
    step: float,
    rank: int = 0,
    world_size: int = 1,
    gpu_model: str = "GPU A",
):
    row = empty_record()
    row.update(
        {
            "run_id": run_id,
            "status": "success",
            "origin": "measured",
            "method": "ring" if world_size > 1 else "single_gpu_sdpa",
            "variant": "default",
            "topology": "single_node",
            "nodes": 1,
            "world_size": world_size,
            "rank": rank,
            "gpu_model": gpu_model,
            "gpu_architecture": "Ampere",
            "global_sequence_length": 1024,
            "batch_size": 1,
            "dtype": "fp16",
            "phase": "forward",
            "repeat": repeat,
            "iteration": iteration,
            "iteration_kind": "measured",
            "measured_iterations": 2,
            "step_seconds": step,
            "max_rank_step_seconds": step,
            "global_tokens_per_second": 1024 / step,
            "peak_allocated_mib": 100 + rank,
            "peak_reserved_mib": 200 + rank,
            "sdpa_backend": "pytorch_sdpa_flash" if world_size == 1 else None,
            "sdpa_backend_verification": "aten_dispatch_operator" if world_size == 1 else None,
            "sdpa_backend_operator": (
                "aten::_scaled_dot_product_flash_attention" if world_size == 1 else None
            ),
            "selected_benchmark_dtype": "fp16",
        }
    )
    if world_size == 1:
        validate_record(row, allow_legacy=False)
    return row


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("step_seconds", float("nan")),
        ("step_seconds", float("inf")),
        ("max_rank_step_seconds", float("-inf")),
        ("global_tokens_per_second", float("nan")),
        ("compute_active_ms", float("inf")),
        ("step_seconds", 0.0),
        ("step_seconds", -0.1),
    ],
)
def test_schema_rejects_nonfinite_or_nonpositive_measured_timings(field, value):
    row = _measured_row(run_id="invalid-timing", repeat=0, iteration=0, step=0.2)
    row[field] = value

    with pytest.raises(InvalidConfiguration):
        validate_record(row, allow_legacy=False)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("peak_allocated_mib", -1.0),
        ("peak_reserved_mib", float("nan")),
        ("device_peak_sampled_mib", float("inf")),
        ("gpu_memory_mib", float("-inf")),
        ("gpu_free_mib", float("nan")),
    ],
)
def test_schema_rejects_negative_or_nonfinite_memory(field, value):
    row = _measured_row(run_id="invalid-memory", repeat=0, iteration=0, step=0.2)
    row[field] = value

    with pytest.raises(InvalidConfiguration):
        validate_record(row, allow_legacy=False)


def test_rank_aggregation_uses_max_step_and_withholds_incomplete_groups():
    rows = [
        _measured_row(run_id="complete", repeat=0, iteration=0, step=0.2, rank=0, world_size=2),
        _measured_row(run_id="complete", repeat=0, iteration=0, step=0.3, rank=1, world_size=2),
        _measured_row(run_id="missing", repeat=0, iteration=0, step=0.2, rank=0, world_size=2),
    ]

    aggregated, withheld = aggregate_rank_records(rows)

    assert len(aggregated) == 1
    assert aggregated[0]["step_seconds"] == pytest.approx(0.3)
    assert aggregated[0]["global_tokens_per_second"] == pytest.approx(1024 / 0.3)
    assert aggregated[0]["peak_allocated_mib"] == 101
    assert len(withheld) == 1


def test_schema_checks_distributed_throughput_against_max_rank_step():
    row = _measured_row(
        run_id="schema-distributed",
        repeat=0,
        iteration=0,
        step=0.25,
        rank=0,
        world_size=2,
    )
    validate_record(row, allow_legacy=False)

    row["global_tokens_per_second"] += 1
    with pytest.raises(InvalidConfiguration, match="global token throughput"):
        validate_record(row, allow_legacy=False)


def test_rank_aggregation_withholds_inconsistent_gpu_models():
    rows = [
        _measured_row(run_id="mixed", repeat=0, iteration=0, step=0.2, rank=0, world_size=2),
        _measured_row(
            run_id="mixed", repeat=0, iteration=0, step=0.3, rank=1, world_size=2, gpu_model="GPU B"
        ),
    ]

    aggregated, withheld = aggregate_rank_records(rows)

    assert aggregated == []
    assert len(withheld) == 2


def test_rank_aggregation_does_not_infer_missing_rank_timing_or_memory():
    rows = [
        _measured_row(run_id="missing-metric", repeat=0, iteration=0, step=0.2, rank=0, world_size=2),
        _measured_row(run_id="missing-metric", repeat=0, iteration=0, step=0.3, rank=1, world_size=2),
    ]
    rows[1]["peak_allocated_mib"] = None

    aggregated, withheld = aggregate_rank_records(rows)

    assert withheld == []
    assert aggregated[0]["global_tokens_per_second"] == pytest.approx(1024 / 0.3)
    assert aggregated[0]["peak_allocated_mib"] is None

    rows[1]["step_seconds"] = None
    aggregated, withheld = aggregate_rank_records(rows)
    assert aggregated == []
    assert len(withheld) == 2


def test_repetition_summary_keeps_runs_distinct_and_reports_variability():
    rows = []
    for repeat, steps in enumerate(((0.5, 0.4), (0.25, 0.2), (1.0, 0.8))):
        run_id = f"repeat-{repeat}"
        rows.extend(
            _measured_row(run_id=run_id, repeat=repeat, iteration=index, step=step)
            for index, step in enumerate(steps)
        )

    summaries, withheld = summarize_result_rows(rows)

    assert withheld == []
    assert len(summaries) == 1
    assert summaries[0]["repeat_count"] == 3
    assert summaries[0]["run_ids"] == ["repeat-0", "repeat-1", "repeat-2"]
    assert summaries[0]["variability_basis"] == "independent_repeats"
    assert summaries[0]["global_tokens_per_second"] == pytest.approx(2304.0)
    assert summaries[0]["throughput_cv_across_repeats"] > 0


@pytest.mark.parametrize("case", ["missing_metadata", "duplicate_index", "missing_index"])
def test_schema_v2_summary_withholds_incomplete_iteration_sets(case):
    rows = [
        _measured_row(run_id="incomplete", repeat=0, iteration=0, step=0.2),
        _measured_row(run_id="incomplete", repeat=0, iteration=1, step=0.3),
    ]
    if case == "missing_metadata":
        rows[0]["measured_iterations"] = None
    elif case == "duplicate_index":
        rows[1]["iteration"] = 0
    else:
        rows.pop()

    summaries, withheld = summarize_result_rows(rows)

    assert summaries == []
    assert len(withheld) == len(rows)


@pytest.mark.parametrize("field", ["phase", "repeat"])
def test_schema_v2_summary_withholds_mixed_phase_or_repeat(field):
    rows = [
        _measured_row(run_id="mixed", repeat=0, iteration=0, step=0.2),
        _measured_row(run_id="mixed", repeat=0, iteration=1, step=0.3),
    ]
    rows[1][field] = "forward_backward" if field == "phase" else 1

    summaries, withheld = summarize_result_rows(rows)

    assert summaries == []
    assert len(withheld) == 2


def test_legacy_rows_are_summarized_separately_and_labeled():
    legacy = _measured_row(run_id="legacy-run", repeat=0, iteration=0, step=0.2)
    legacy["schema_version"] = 1
    legacy["measured_iterations"] = None

    summaries, withheld = summarize_result_rows([legacy])

    assert withheld == []
    assert summaries[0]["summary_validation"] == "legacy_unvalidated"


def test_schema_v2_missing_iteration_kind_is_withheld():
    row = _measured_row(run_id="missing-kind", repeat=0, iteration=0, step=0.2)
    row["iteration_kind"] = None

    summaries, withheld = summarize_result_rows([row])

    assert summaries == []
    assert len(withheld) == 1


def test_schema_v2_sdpa_summary_requires_verified_backend_metadata():
    row = _measured_row(run_id="unverified-sdpa", repeat=0, iteration=0, step=0.2)
    row["sdpa_backend_verification"] = None

    summaries, withheld = summarize_result_rows([row])

    assert summaries == []
    assert len(withheld) == 1


@pytest.mark.parametrize("field", ["gpu_model", "torch_version", "config_sha256"])
def test_schema_v2_summary_withholds_mixed_configuration_or_provenance(field):
    rows = [
        _measured_row(run_id="mixed-provenance", repeat=0, iteration=0, step=0.2),
        _measured_row(run_id="mixed-provenance", repeat=0, iteration=1, step=0.3),
    ]
    rows[0][field] = "revision-a"
    rows[1][field] = "revision-b"

    summaries, withheld = summarize_result_rows(rows)

    assert summaries == []
    assert len(withheld) == 2


@pytest.mark.parametrize(
    "field",
    [
        "torch_version",
        "torch_cuda_build",
        "nccl_version",
        "cuda_driver_version",
        "cuda_runtime_version",
        "dependency_versions",
        "upstream_commits",
        "source_tree_sha256",
        "config_sha256",
    ],
)
def test_summary_comparison_separates_runtime_and_dependency_provenance(field):
    rows = [
        _measured_row(run_id=f"provenance-{repeat}", repeat=repeat, iteration=0, step=0.2)
        for repeat in range(2)
    ]
    for index, row in enumerate(rows):
        row["measured_iterations"] = 1
        row[field] = (
            {"dependency": f"v{index}"}
            if field in {"dependency_versions", "upstream_commits"}
            else f"revision-{index}"
        )

    summaries, withheld = summarize_result_rows(rows)

    assert withheld == []
    assert len(summaries) == 2
    assert all(summary["repeat_count"] == 1 for summary in summaries)


@pytest.mark.parametrize(
    ("world_size", "ranks"),
    [(2, [0, 0]), (2, [0]), (0, [0]), (2, [0, 2])],
)
def test_rank_aggregation_withholds_duplicate_missing_or_invalid_ranks(world_size, ranks):
    rows = [
        _measured_row(
            run_id="malformed-ranks",
            repeat=0,
            iteration=0,
            step=0.2,
            rank=rank,
            world_size=world_size,
        )
        for rank in ranks
    ]

    aggregated, withheld = aggregate_rank_records(rows)

    assert aggregated == []
    assert len(withheld) == len(rows)


@pytest.mark.parametrize("field", ["phase", "repeat"])
def test_rank_group_identity_keeps_mixed_phase_and_repeat_separate(field):
    rows = [
        _measured_row(run_id="mixed-rank-identity", repeat=0, iteration=0, step=0.2, rank=rank, world_size=2)
        for rank in range(2)
    ]
    rows[1][field] = "forward_backward" if field == "phase" else 1

    aggregated, withheld = aggregate_rank_records(rows)

    assert aggregated == []
    assert len(withheld) == 2


@pytest.mark.parametrize("field", ["torch_version", "cuda_driver_version", "source_tree_sha256"])
def test_rank_aggregation_withholds_inconsistent_software_provenance(field):
    rows = [
        _measured_row(run_id="mixed-runtime", repeat=0, iteration=0, step=0.2, rank=rank, world_size=2)
        for rank in range(2)
    ]
    rows[0][field] = "version-a"
    rows[1][field] = "version-b"

    aggregated, withheld = aggregate_rank_records(rows)

    assert aggregated == []
    assert len(withheld) == 2


def test_summary_excludes_incomplete_distributed_repetition():
    rows = [
        _measured_row(
            run_id="complete-repeat",
            repeat=0,
            iteration=0,
            step=0.2,
            rank=rank,
            world_size=2,
        )
        for rank in range(2)
    ]
    incomplete = _measured_row(
        run_id="incomplete-repeat",
        repeat=1,
        iteration=0,
        step=0.2,
        rank=0,
        world_size=2,
    )
    rows.append(incomplete)
    for row in rows:
        row["measured_iterations"] = 1

    summaries, withheld = summarize_result_rows(rows)

    assert len(summaries) == 1
    assert summaries[0]["repeat_count"] == 1
    assert summaries[0]["run_ids"] == ["complete-repeat"]
    assert len(withheld) == 1


def test_launcher_timeout_kills_the_process_group(tmp_path):
    child_pid_path = tmp_path / "child.pid"
    child_source = "import time; time.sleep(60)"
    parent_source = (
        "import pathlib, subprocess, sys, time; "
        f"child=subprocess.Popen([sys.executable, '-c', {child_source!r}]); "
        f"pathlib.Path({str(child_pid_path)!r}).write_text(str(child.pid)); "
        "time.sleep(60)"
    )

    result = distributed_repeats._run_launcher(
        [sys.executable, "-c", parent_source],
        timeout_seconds=0.3,
        cleanup_grace_seconds=1.0,
    )

    assert result.timed_out is True
    assert result.cleanup_succeeded is True
    child_pid = int(child_pid_path.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


def _write_rank_output(base: Path, rank: int, rows: list[dict]):
    write_jsonl(base.with_name(f"{base.stem}.rank{rank}{base.suffix}"), rows)


def _distributed_rows(run_id: str, repeat: int, rank: int, iterations=range(2)):
    return [
        _measured_row(
            run_id=run_id,
            repeat=repeat,
            iteration=iteration,
            step=0.2,
            rank=rank,
            world_size=2,
        )
        for iteration in iterations
    ]


def _run_repetition_fixture(tmp_path, monkeypatch, write_outputs):
    config = {
        "independent_repeats": 1,
        "measured_iterations": 2,
        "process_group_timeout_seconds": 30,
    }
    monkeypatch.setattr(distributed_repeats, "load_config", lambda _path: config)

    def launcher(command, _timeout, _grace):
        output = Path(command[command.index("--output") + 1])
        run_id = command[command.index("--run-id") + 1]
        repeat = int(command[command.index("--repeat-index") + 1])
        write_outputs(output, run_id, repeat)
        return distributed_repeats.LauncherResult(0, "", "")

    monkeypatch.setattr(distributed_repeats, "_run_launcher", launcher)
    args = types.SimpleNamespace(
        config="mock-config.yaml",
        nproc_per_node=2,
        output_dir=str(tmp_path),
        method="ring",
        seq_len=1024,
        phase="forward",
        variant="basic",
        ulysses_degree=None,
        ring_degree=None,
        placement="ulysses_low",
        orchestration_timeout_seconds=10.0,
        cleanup_grace_seconds=0.1,
    )
    return distributed_repeats.run_repetitions(args)


def test_missing_rank_output_marks_attempt_incomplete(tmp_path, monkeypatch):
    def write_outputs(base, run_id, repeat):
        _write_rank_output(base, 0, _distributed_rows(run_id, repeat, 0))

    manifest = _run_repetition_fixture(tmp_path, monkeypatch, write_outputs)

    assert manifest["runs"][0]["status"] == "incomplete"
    assert any("missing rank output file" in error for error in manifest["runs"][0]["validation_errors"])


def test_unexpected_rank_output_marks_attempt_incomplete(tmp_path, monkeypatch):
    def write_outputs(base, run_id, repeat):
        for rank in range(3):
            _write_rank_output(base, rank, _distributed_rows(run_id, repeat, rank))

    manifest = _run_repetition_fixture(tmp_path, monkeypatch, write_outputs)

    assert manifest["runs"][0]["status"] == "incomplete"
    assert any("outside world_size" in error for error in manifest["runs"][0]["validation_errors"])


def test_duplicate_rank_output_files_are_rejected(tmp_path, monkeypatch):
    def write_outputs(base, run_id, repeat):
        rank_zero = _distributed_rows(run_id, repeat, 0)
        _write_rank_output(base, 0, rank_zero)
        _write_rank_output(base, 1, _distributed_rows(run_id, repeat, 1))
        base.with_name(f"{base.stem}.rank00{base.suffix}").write_text(
            "\n".join(json.dumps(row) for row in rank_zero) + "\n",
            encoding="utf-8",
        )

    manifest = _run_repetition_fixture(tmp_path, monkeypatch, write_outputs)

    assert manifest["runs"][0]["status"] == "incomplete"
    assert any("duplicate rank output files" in error for error in manifest["runs"][0]["validation_errors"])


@pytest.mark.parametrize("mismatch", ["run_id", "repeat", "rank", "world_size"])
def test_mismatched_rank_output_identity_is_rejected(tmp_path, monkeypatch, mismatch):
    def write_outputs(base, run_id, repeat):
        _write_rank_output(base, 0, _distributed_rows(run_id, repeat, 0))
        wrong_run = run_id if mismatch != "run_id" else "stale-run"
        wrong_repeat = repeat if mismatch != "repeat" else repeat + 1
        wrong_rank = 0 if mismatch == "rank" else 1
        wrong_world_size = 3 if mismatch == "world_size" else 2
        rows = [
            _measured_row(
                run_id=wrong_run,
                repeat=wrong_repeat,
                iteration=iteration,
                step=0.2,
                rank=wrong_rank,
                world_size=wrong_world_size,
            )
            for iteration in range(2)
        ]
        _write_rank_output(base, 1, rows)

    manifest = _run_repetition_fixture(tmp_path, monkeypatch, write_outputs)

    assert manifest["runs"][0]["status"] == "incomplete"
    matching = {
        "run_id": "run_id",
        "repeat": "repeat",
        "rank": "rank",
        "world_size": "world_size",
    }[mismatch]
    assert any(matching in error for error in manifest["runs"][0]["validation_errors"])


@pytest.mark.parametrize("malformed_payload", ["json", "encoding"])
def test_malformed_rank_file_preserves_valid_other_rank_output(tmp_path, monkeypatch, malformed_payload):
    def write_outputs(base, run_id, repeat):
        _write_rank_output(base, 0, _distributed_rows(run_id, repeat, 0))
        malformed = base.with_name(f"{base.stem}.rank1{base.suffix}")
        if malformed_payload == "json":
            malformed.write_text("{ malformed json }\n", encoding="utf-8")
        else:
            malformed.write_bytes(b"\xff\n")

    manifest = _run_repetition_fixture(tmp_path, monkeypatch, write_outputs)

    attempt = manifest["runs"][0]
    assert attempt["status"] == "incomplete"
    rank_zero = next(report for report in attempt["file_reports"] if report["filename_rank"] == 0)
    rank_one = next(report for report in attempt["file_reports"] if report["filename_rank"] == 1)
    assert rank_zero["records_accepted"] == 2
    assert any("line 1" in error or "file read error" in error for error in rank_one["errors"])
    assert Path(rank_zero["path"]).is_file()


def test_partial_iteration_output_marks_attempt_incomplete(tmp_path, monkeypatch):
    def write_outputs(base, run_id, repeat):
        for rank in range(2):
            _write_rank_output(base, rank, _distributed_rows(run_id, repeat, rank, range(1)))

    manifest = _run_repetition_fixture(tmp_path, monkeypatch, write_outputs)

    assert manifest["runs"][0]["status"] == "incomplete"
    assert sum("expected 2 measured rows" in error for error in manifest["runs"][0]["validation_errors"]) == 2


def test_timeout_preserves_partial_files_and_continues_to_next_repetition(tmp_path, monkeypatch):
    config = {
        "independent_repeats": 2,
        "measured_iterations": 2,
        "process_group_timeout_seconds": 30,
    }
    monkeypatch.setattr(distributed_repeats, "load_config", lambda _path: config)
    calls = []

    def launcher(command, timeout, grace):
        run_id = command[command.index("--run-id") + 1]
        repeat = int(command[command.index("--repeat-index") + 1])
        output = Path(command[command.index("--output") + 1])
        calls.append((repeat, timeout, grace))
        if repeat == 0:
            _write_rank_output(output, 0, _distributed_rows(run_id, repeat, 0, range(1)))
            return distributed_repeats.LauncherResult(
                -signal.SIGTERM,
                "",
                "mock timeout",
                timed_out=True,
                cleanup_succeeded=True,
            )
        for rank in range(2):
            _write_rank_output(output, rank, _distributed_rows(run_id, repeat, rank))
        return distributed_repeats.LauncherResult(0, "", "")

    monkeypatch.setattr(distributed_repeats, "_run_launcher", launcher)
    args = types.SimpleNamespace(
        config="mock-config.yaml",
        nproc_per_node=2,
        output_dir=str(tmp_path),
        method="ring",
        seq_len=1024,
        phase="forward",
        variant="basic",
        ulysses_degree=None,
        ring_degree=None,
        placement="ulysses_low",
        orchestration_timeout_seconds=42.0,
        cleanup_grace_seconds=0.25,
    )

    manifest = distributed_repeats.run_repetitions(args)

    assert [call[0] for call in calls] == [0, 1]
    assert all(call[1:] == (42.0, 0.25) for call in calls)
    assert [run["status"] for run in manifest["runs"]] == ["failed", "success"]
    assert manifest["runs"][0]["timed_out"] is True
    assert manifest["runs"][0]["cleanup_succeeded"] is True
    assert len(manifest["runs"][0]["rank_outputs"]) == 1
    assert Path(manifest["runs"][0]["rank_outputs"][0]).is_file()
    assert manifest["run_summaries"][0]["run_ids"] == [manifest["runs"][1]["run_id"]]


def test_baseline_sweep_runs_configured_repeats_and_preserves_oom(tmp_path, monkeypatch):
    config = {
        "independent_repeats": 3,
        "colab_baseline_sequence_lengths": [1024],
        "batch_size": 1,
    }
    support = {"status": "ready", "dtype": "fp16", "backend": "pytorch_sdpa_flash"}
    monkeypatch.setattr(baseline, "load_config", lambda _path: config)
    monkeypatch.setattr(baseline, "detect_baseline_support", lambda: support)
    invoked = []

    def run_worker(command, **_kwargs):
        output = Path(command[command.index("--output") + 1])
        repeat = int(command[command.index("--repeat-index") + 1])
        phase = command[command.index("--phase") + 1]
        invoked.append((phase, repeat, output))
        if phase == "forward" and repeat == 1:
            row = empty_record()
            row.update(
                {
                    "run_id": str(uuid.uuid4()),
                    "status": "oom",
                    "origin": "measured",
                    "method": "single_gpu_sdpa",
                    "phase": phase,
                    "repeat": repeat,
                    "iteration_kind": "measured",
                    "error_reason": "mock OOM",
                }
            )
            write_jsonl(output, [row])
            return types.SimpleNamespace(returncode=baseline.OOM_RETURN_CODE, stderr="mock OOM", stdout="")

        run_id = str(uuid.uuid4())
        rows = []
        for kind, indices in (("warmup", range(1)), ("measured", range(2))):
            for index in indices:
                row = empty_record()
                row.update(
                    {
                        "run_id": run_id,
                        "status": "success",
                        "origin": "measured",
                        "method": "single_gpu_sdpa",
                        "variant": support["backend"],
                        "topology": "single_node",
                        "nodes": 1,
                        "world_size": 1,
                        "rank": 0,
                        "global_sequence_length": 1024,
                        "batch_size": 1,
                        "dtype": "fp16",
                        "selected_benchmark_dtype": "fp16",
                        "phase": phase,
                        "repeat": repeat,
                        "iteration": index,
                        "iteration_kind": kind,
                        "warmup_iterations": 1,
                        "measured_iterations": 2,
                        "step_seconds": 0.1 if kind == "warmup" else 0.2 + index * 0.1,
                        "sdpa_backend": support["backend"],
                        "sdpa_backend_verification": "aten_dispatch_operator",
                        "sdpa_backend_operator": "aten::_scaled_dot_product_flash_attention",
                    }
                )
                if kind == "measured":
                    row.update(
                        {
                            "max_rank_step_seconds": row["step_seconds"],
                            "global_tokens_per_second": 1024 / row["step_seconds"],
                            "peak_allocated_mib": 100.0,
                            "peak_reserved_mib": 200.0,
                        }
                    )
                rows.append(row)
        write_jsonl(output, rows)
        return types.SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(baseline.subprocess, "run", run_worker)

    manifest = baseline.sweep_subprocess("mock-config.yaml", str(tmp_path))

    assert len(invoked) == 6
    assert {repeat for _phase, repeat, _path in invoked} == {0, 1, 2}
    assert all(manifest["sweep_id"] in path.name for _phase, _repeat, path in invoked)
    oom_attempt = next(row for row in manifest["lengths"] if row["returncode"] == baseline.OOM_RETURN_CODE)
    oom_rows = read_jsonl(Path(oom_attempt["output"]))
    assert oom_rows[0]["status"] == "oom"
    assert all(
        {"warmup", "measured"}
        == {row["iteration_kind"] for row in read_jsonl(path)}
        for _phase, repeat, path in invoked
        if not (_phase == "forward" and repeat == 1)
    )
    forward_summary = next(
        row for row in manifest["run_summaries"] if row["phase"] == "forward"
    )
    assert forward_summary["repeat_count"] == 2
    assert manifest["configured_independent_repeats"] == 3


def test_license_gate_does_not_import_lightseq_without_approval(monkeypatch):
    monkeypatch.delenv(LICENSE_APPROVAL_ENV, raising=False)
    monkeypatch.delenv(LICENSE_REFERENCE_ENV, raising=False)
    imported = []

    def import_module(name):
        imported.append(name)
        raise ImportError(name)

    monkeypatch.setattr("spbench.dependencies.importlib.import_module", import_module)

    dependencies = probe_dependencies()
    approved, reason = distflashattn_license_approval()

    assert dependencies["lightseq"] is False
    assert "lightseq_async_attn" not in imported
    assert dependencies["distflashattn_license_approved"] is False
    assert approved is False
    assert "no project license file" in reason


def test_license_gate_requires_a_reference_even_with_flag(monkeypatch):
    monkeypatch.setenv(LICENSE_APPROVAL_ENV, "1")
    monkeypatch.delenv(LICENSE_REFERENCE_ENV, raising=False)

    approved, reason = distflashattn_license_approval()

    assert approved is False
    assert LICENSE_REFERENCE_ENV in reason


def test_distflashattn_adapter_is_blocked_before_import_without_approval(monkeypatch):
    monkeypatch.delenv(LICENSE_APPROVAL_ENV, raising=False)
    monkeypatch.delenv(LICENSE_REFERENCE_ENV, raising=False)

    availability = DistFlashAttnAdapter().availability()

    assert availability.ready is False
    assert "no project license file" in availability.reason
