"""Regression coverage for the corrective pass. Gloo is not reported as NCCL."""

import json
import socket
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch

from spbench.benchmark import main as benchmark_main
from spbench.collective_check import (
    exchange_matches,
    repeated_all_to_all_expected,
    tagged_receive_vector,
    tagged_send_vector,
)
from spbench.correctness import (
    assemble_bshd,
    causal_reference_ignores_future_keys,
    evidence_problem,
    matching_evidence,
    optimizer_step_changes_parameter,
)
from spbench.cuda_correctness import main as correctness_main
from spbench.hardware import verified_transport_from_evidence
from spbench.inputs import generate_bshd
from spbench.plots import _comparison_columns
from spbench.profiling import real_trace_classification_status, summarize_synthetic_trace
from spbench.readiness import assess, main as readiness_main, software_problems
from spbench.schema import read_jsonl
from spbench.server_env import server_stack_report
from spbench.sweep import (
    capacity_from_outcomes,
    classify_process_result,
    collect_rank_outputs,
    main as sweep_main,
    next_progressive_length,
    terminate_process,
    torchrun_command,
)


def _gloo(nproc: int, extra: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--nproc-per-node",
            str(nproc),
            "--master-addr=127.0.0.1",
            f"--master-port={port}",
            "-m",
            "spbench.collective_check",
            "--backend",
            "gloo",
            *extra,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )


def test_repeated_exchange_is_not_the_local_vector():
    assert repeated_all_to_all_expected([1, 2]) == [1.0, 2.0]
    assert not exchange_matches([1, 1], [1, 2])
    assert tagged_send_vector(0, 2) == [0, 1]
    assert tagged_receive_vector(0, 2) == [0, 1000]
    assert tagged_receive_vector(1, 4) == [1, 1001, 2001, 3001]


def test_gloo_exchange_for_two_and_four_ranks(tmp_path: Path):
    env = {**dict(**__import__("os").environ), "SPBENCH_SMOKE_BACKEND": "gloo"}
    for nproc in (2, 4):
        report_dir = tmp_path / f"world{nproc}"
        completed = _gloo(nproc, ["--report-dir", str(report_dir)], env)
        assert completed.returncode == 0, completed.stderr
        overall = json.loads((report_dir / "gloo-overall.json").read_text())
        assert overall["status"] == "PASS"
        assert overall["backend"] == "gloo"
        assert overall["nccl_validated"] is False
        assert "NCCL process group" not in overall["note"]


def test_bad_exchange_fails_on_every_rank(tmp_path: Path):
    env = {**dict(**__import__("os").environ), "SPBENCH_INJECT_BAD_ALL_TO_ALL": "1"}
    report_dir = tmp_path / "bad"
    completed = _gloo(2, ["--report-dir", str(report_dir)], env)
    assert completed.returncode == 1, completed.stderr
    overall = json.loads((report_dir / "gloo-overall.json").read_text())
    assert overall["status"] == "FAIL"
    assert overall["rank_failures"] == [1, 1]
    assert overall["nccl_validated"] is False


def test_reconstruction_and_evidence_rejection(tmp_path: Path):
    chunks = [torch.tensor([[[[1.0]]]]), torch.tensor([[[[2.0]]]])]
    assembled = assemble_bshd(chunks, [[1], [0]], 2)
    assert torch.equal(assembled.view(-1), torch.tensor([2.0, 1.0]))
    query = generate_bshd(range(4), 1, 1, 4, 7, "q")
    key = generate_bshd(range(4), 1, 1, 4, 7, "k")
    value = generate_bshd(range(4), 1, 1, 4, 7, "v")
    assert causal_reference_ignores_future_keys(query, key, value)
    assert optimizer_step_changes_parameter()
    mismatch = {
        "status": "success",
        "method": "ulysses",
        "variant": "default",
        "world_size": 2,
        "global_sequence_length": 128,
        "dtype": "bf16",
        "placement": "ulysses_low",
        "phase": "forward_backward",
    }
    assert evidence_problem(
        mismatch, method="ring", variant="basic", world_size=2,
        sequence_length=128, dtype="bf16", placement="ulysses_low", phase="forward",
    )
    (tmp_path / "wrong.json").write_text(json.dumps(mismatch), encoding="utf-8")
    assert matching_evidence(
        str(tmp_path), method="ring", variant="basic", world_size=2,
        sequence_length=128, dtype="bf16", placement="ulysses_low", phase="forward",
    ) is None


def test_benchmark_refuses_measurement_without_correctness_evidence(tmp_path: Path):
    import os

    output = tmp_path / "blocked.jsonl"
    previous = os.environ.get("WORLD_SIZE")
    os.environ["WORLD_SIZE"] = "2"
    try:
        code = benchmark_main([
            "--method", "ring", "--seq-len", "128", "--phase", "forward",
            "--output", str(output), "--correctness-dir", str(tmp_path / "missing"),
        ])
    finally:
        if previous is None:
            os.environ.pop("WORLD_SIZE", None)
        else:
            os.environ["WORLD_SIZE"] = previous
    assert code == 2
    rows = read_jsonl(output.with_name(output.stem + ".rank0" + output.suffix))
    assert rows[0]["status"] == "blocked"
    assert "correctness" in rows[0]["error_reason"]


def test_cuda_correctness_is_blocked_without_cuda():
    if torch.cuda.is_available():
        return
    code = correctness_main(["--method", "ring", "--seq-len", "128"])
    assert code == 2


def test_process_classification_and_pilot_refusal(tmp_path: Path):
    assert classify_process_result(1, "CUDA out of memory", False) == "oom"
    assert classify_process_result(1, "", True) == "timeout"
    assert classify_process_result(1, "adapter missing", False) == "unrelated_failure"
    capacity = capacity_from_outcomes([(128, "success"), (256, "oom")])
    assert capacity["largest_successful_length"] == 128
    assert capacity["first_verified_oom_length"] == 256
    assert capacity["censored"] is False
    assert capacity["maximum_length_claimed"] is False
    assert next_progressive_length([128, 256, 512], {128: "success"}) == 256
    assert next_progressive_length([128, 256], {128: "oom"}) is None
    try:
        torchrun_command(
            nproc=2, method="ring", seq_len=128, phase="forward", extra=[], output="out.jsonl", nnodes=2,
        )
    except ValueError as exc:
        assert "master address" in str(exc)
    else:
        raise AssertionError("multi-node command was built without a master address")
    command = torchrun_command(
        nproc=2, method="ring", seq_len=128, phase="forward", extra=[], output="out.jsonl",
        nnodes=2, master_addr="10.0.0.8",
    )
    assert "--nnodes" in command and "2" in command
    directory = tmp_path / "ranks"
    directory.mkdir()
    (directory / "case.rank0.jsonl").write_text("{}\n", encoding="utf-8")
    collected = collect_rank_outputs(directory, 2)
    assert collected["complete"] is False
    assert collected["missing_ranks"] == [1]
    code = sweep_main(["--config", "configs/benchmark.yaml", "--execute"])
    assert code == 2
    manifest = tmp_path / "pilot.json"
    code = sweep_main([
        "--config", "configs/benchmark.yaml", "--execute", "--authorize",
        "--method", "ring", "--seq-len", "128", "--phase", "forward", "--world-size", "2",
        "--output", str(manifest),
    ])
    assert code == 0
    payload = json.loads(manifest.read_text())
    assert payload["launches"] == []
    assert payload["measured"] is False
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    terminate_process(process)
    assert process.poll() is not None


def test_synthetic_trace_cannot_enter_throughput_plots():
    summary = summarize_synthetic_trace({
        "source": "synthetic",
        "ranks": [
            {"compute": [[0, 10]], "communication": [[8, 12]]},
            {"compute": [[0, 6]], "communication": [[0, 2]]},
        ],
    })
    assert summary["eligible_for_throughput_plot"] is False
    assert summary["hardware_validated"] is False
    assert summary["ranks"][0]["overlap_ms"] == 2
    assert summary["compute_imbalance"] > 0
    assert real_trace_classification_status()["status"] == "NOT_RUN"
    frame = pd.DataFrame({"attention_backend": ["flash_attn", "pytorch_sdpa"], "placement": ["ulysses_low", "ring_low"]})
    columns = _comparison_columns(frame)
    assert "attention_backend" in columns and "placement" in columns


def test_transport_is_not_invented_and_server_setup_stops_without_cuda():
    assert verified_transport_from_evidence(None) is None
    assert verified_transport_from_evidence({"source": "guess", "observed": "PCIe", "command_output": "x"}) is None
    assert verified_transport_from_evidence({"source": "nvidia-smi topo -m", "observed": "PCIe"}) is None
    report = server_stack_report()
    assert report["validated_on_this_machine"] is False
    assert report["packages"]["flash_attn"]["compatible"] == "NOT_VALIDATED"
    completed = subprocess.run(["bash", "scripts/prepare_server_env.sh"], check=False, capture_output=True, text=True)
    if torch.cuda.is_available():
        return
    assert completed.returncode == 2
    assert "requirements-cpu-dev.txt" in completed.stderr
    assert "--system-site-packages" in completed.stderr


def test_readiness_requires_a_real_pytest_log(tmp_path: Path):
    problems = software_problems()
    assert problems == []
    missing = assess(pytest_exit=None, pytest_log=None, software=[])
    assert missing["verdict"] == "NOT_READY"
    log = tmp_path / "pytest.log"
    log.write_text("passed\n", encoding="utf-8")
    ready = assess(pytest_exit=0, pytest_log=str(log), software=[])
    assert ready["verdict"] == "SOFTWARE_READY_FOR_GPU_VALIDATION"
    assert ready["gates"]["G3"]["status"] in {"BLOCKED", "NOT_RUN"}
    assert ready["gates"]["G5"]["status"] == "NOT_RUN"
    assert ready["gates"]["G6"]["status"] == "BLOCKED"
    code = readiness_main(["--output", str(tmp_path / "readiness.json"), "--require", "SOFTWARE_READY_FOR_GPU_VALIDATION"])
    assert code == 1
