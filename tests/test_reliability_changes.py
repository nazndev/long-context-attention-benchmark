from __future__ import annotations

import contextlib
import sys
import types
import uuid
from pathlib import Path

import pytest
import torch

from spbench import baseline, hardware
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
