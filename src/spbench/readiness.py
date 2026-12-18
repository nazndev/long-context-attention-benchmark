"""Acceptance gates. A caller-supplied pass flag is not evidence.

Software readiness requires the checks in ``software_problems`` and a pytest log
with exit code 0. GPU, network, and real-trace gates stay BLOCKED or NOT_RUN
until this process has that hardware evidence.
"""

from __future__ import annotations

import argparse
import ast
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from spbench.config import load_config
from spbench.correctness import cuda_adapter_status
from spbench.hardware import detect_hardware
from spbench.profiling import real_trace_classification_status
from spbench.revision import head_commit, running_commit_contains

REQUIRED_ANCESTOR = "20f8b9ec4691a5b2517857411048d3c522388887"
ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = (
    "notebooks/01_colab_setup_and_preliminary.ipynb",
    "notebooks/02_colab_single_gpu_baseline.ipynb",
    "notebooks/03_distributed_gpu_experiments.ipynb",
    "notebooks/03_kaggle_two_gpu.ipynb",
    "notebooks/04_results_and_decision_guide.ipynb",
    "notebooks/05_server_gpu_steps.ipynb",
)
VERDICT_ORDER = (
    "NOT_READY",
    "SOFTWARE_READY_FOR_GPU_VALIDATION",
    "GPU_PILOT_VALIDATED",
)


def _gate(status: str, evidence: str, action: str = "") -> dict[str, str]:
    item = {"status": status, "evidence": evidence}
    if action:
        item["action"] = action
    return item


def software_problems() -> list[str]:
    """Missing required software is a problem. Hardware absence is not."""

    problems: list[str] = []
    try:
        from spbench.collective_check import repeated_all_to_all_expected, tagged_receive_vector
        from spbench.correctness import assemble_bshd, evidence_problem
        from spbench.profiling import summarize_synthetic_trace
        from spbench.sweep import capacity_from_outcomes, classify_process_result
        import torch

        if repeated_all_to_all_expected([1, 2]) != [1.0, 2.0]:
            problems.append("all-to-all expected value is wrong")
        if tagged_receive_vector(0, 2) == [0, 0]:
            problems.append("tagged all-to-all payload does not identify the source")
        chunks = [torch.ones(1, 1, 1, 1), torch.ones(1, 1, 1, 1) * 2]
        assembled = assemble_bshd(chunks, [[1], [0]], 2)
        if assembled[0, 0, 0, 0].item() != 2 or assembled[0, 1, 0, 0].item() != 1:
            problems.append("global token reconstruction failed")
        if evidence_problem({"status": "fail"}, method="ring", variant="basic", world_size=2, sequence_length=128, dtype="bf16", placement="ulysses_low", phase="forward") is None:
            problems.append("a failed correctness report was accepted")
        summary = summarize_synthetic_trace({
            "source": "synthetic",
            "ranks": [{"compute": [[0, 10]], "communication": [[8, 12]]}],
        })
        if summary.get("eligible_for_throughput_plot") is not False:
            problems.append("profile summary can enter a throughput plot")
        if classify_process_result(1, "CUDA out of memory", False) != "oom":
            problems.append("OOM classification failed")
        if capacity_from_outcomes([(128, "success")]).get("maximum_length_claimed") is not False:
            problems.append("capacity claimed an untested maximum")
    except Exception as exc:
        problems.append(f"software import check failed: {type(exc).__name__}: {exc}")
    problems.extend(_notebook_problems())
    script = ROOT / "scripts/prepare_server_env.sh"
    if not script.is_file() or "requirements-cpu-dev.txt" not in script.read_text(encoding="utf-8"):
        problems.append("server environment script does not reject the CPU lockfile")
    if script.is_file() and "--system-site-packages" not in script.read_text(encoding="utf-8"):
        problems.append("server environment script does not inherit a CUDA PyTorch")
    benchmark = (ROOT / "src/spbench/benchmark.py").read_text(encoding="utf-8")
    if "matching_evidence" not in benchmark or "diagnostic" not in benchmark:
        problems.append("benchmark does not gate measurements on correctness evidence")
    try:
        load_config(ROOT / "configs/benchmark.yaml")
    except Exception as exc:
        problems.append(f"benchmark config failed: {type(exc).__name__}: {exc}")
    return problems


def _notebook_problems() -> list[str]:
    import nbformat

    problems = []
    for name in NOTEBOOKS:
        path = ROOT / name
        try:
            text = path.read_text(encoding="utf-8")
            json.loads(text)
            notebook = nbformat.reads(text, as_version=4)
            nbformat.validate(notebook)
        except Exception as exc:
            problems.append(f"{name} is not valid notebook JSON: {type(exc).__name__}: {exc}")
            continue
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            source = cell.source if isinstance(cell.source, str) else "".join(cell.source)
            try:
                ast.parse(source)
            except SyntaxError as exc:
                problems.append(f"{name} cell {index} does not compile: {exc}")
    return problems


def assess(
    *,
    pytest_exit: int | None,
    pytest_log: str | None,
    software: list[str] | None = None,
) -> dict[str, Any]:
    hardware = detect_hardware()
    cuda = bool(hardware["cuda_available"])
    gpu_count = int(hardware["cuda_device_count"])
    commit = head_commit()
    ancestor_ok = running_commit_contains(REQUIRED_ANCESTOR)
    problems = software_problems() if software is None else software
    log_path = Path(pytest_log) if pytest_log else None
    log_ok = bool(log_path and log_path.is_file() and log_path.stat().st_size > 0 and pytest_exit == 0)
    if problems:
        g1 = _gate("FAIL", "software checks failed: " + "; ".join(problems), "Fix the listed software checks and rerun pytest.")
    elif log_ok:
        g1 = _gate("PASS", f"pytest exit 0 log={log_path} revision={commit}")
    elif pytest_exit not in (None, 0):
        g1 = _gate("FAIL", f"pytest exit {pytest_exit} log={pytest_log}", "Fix the failing tests and rerun.")
    else:
        g1 = _gate("NOT_RUN", "No pytest log with exit code 0 was supplied.", "Run pytest and pass the log path and exit code.")
    config_ok = not any(item.startswith("benchmark config failed") for item in problems)
    if not cuda:
        distributed = _gate(
            "BLOCKED",
            "CUDA is not available in this process.",
            "Run the NCCL smoke and the length-128 pilots on the GPU server.",
        )
    elif gpu_count < 2:
        distributed = _gate("BLOCKED", f"CUDA device count is {gpu_count}.", "Use a machine with at least two NVIDIA GPUs.")
    else:
        distributed = _gate(
            "NOT_RUN",
            f"{gpu_count} CUDA devices are visible. This process has not recorded an NCCL pass.",
            "Run notebooks/05_server_gpu_steps.ipynb from the top.",
        )
    trace = real_trace_classification_status()
    report = {
        "host": platform.platform(),
        "git_commit": commit,
        "required_ancestor": REQUIRED_ANCESTOR,
        "required_ancestor_present": ancestor_ok,
        "config_loads": config_ok,
        "pytest_exit": pytest_exit,
        "pytest_log": str(log_path) if log_path else None,
        "software_problems": problems,
        "cuda_adapter": cuda_adapter_status(),
        "real_trace": trace,
        "gates": {
            "G0": _gate(
                "PASS" if commit and ancestor_ok and config_ok else "FAIL",
                f"HEAD={commit}; ancestor {REQUIRED_ANCESTOR} present={ancestor_ok}; config_loads={config_ok}",
            ),
            "G1": g1,
            "G2": _gate(
                "NOT_RUN" if cuda else "BLOCKED",
                "Single-GPU baseline evidence from Colab is historical and is not re-measured here.",
            ),
            "G3": distributed,
            "G4": _gate(
                "BLOCKED" if gpu_count < 4 else "NOT_RUN",
                "Genuine USP needs four GPUs and a passing CUDA correctness report.",
            ),
            "G5": _gate(trace["status"], trace["reason"]),
            "G6": _gate(
                "BLOCKED",
                "This process has not verified PCIe or 100 Gb Ethernet.",
                "Record nvidia-smi topo -m and the NIC link speed on the server.",
            ),
            "G7": _gate(
                "BLOCKED",
                "Full experiments wait on G3, G4, G5, and G6.",
                "Do not launch the full matrix from this Mac.",
            ),
        },
    }
    statuses = {item["status"] for item in report["gates"].values()}
    if "FAIL" in statuses or report["gates"]["G1"]["status"] != "PASS":
        verdict = "NOT_READY"
    elif report["gates"]["G3"]["status"] == "PASS" and report["gates"]["G4"]["status"] == "PASS":
        verdict = "GPU_PILOT_VALIDATED"
    else:
        verdict = "SOFTWARE_READY_FOR_GPU_VALIDATION"
    report["verdict"] = verdict
    return report


def verdict_satisfies(actual: str, required: str) -> bool:
    if actual not in VERDICT_ORDER or required not in VERDICT_ORDER:
        return False
    return VERDICT_ORDER.index(actual) >= VERDICT_ORDER.index(required)


def write_report(path: str | Path, *, pytest_exit: int | None, pytest_log: str | None) -> dict[str, Any]:
    payload = assess(pytest_exit=pytest_exit, pytest_log=pytest_log)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the readiness gates from recorded checks.")
    parser.add_argument("--output", default="reports/generated/readiness.json")
    parser.add_argument("--pytest-log", default=None)
    parser.add_argument("--pytest-exit", type=int, default=None)
    parser.add_argument("--run-pytest", action="store_true")
    parser.add_argument("--require", default="SOFTWARE_READY_FOR_GPU_VALIDATION")
    args = parser.parse_args(argv)
    log = args.pytest_log
    exit_code = args.pytest_exit
    if args.run_pytest:
        destination = Path("results/processed/pytest_readiness.log")
        destination.parent.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False, capture_output=True, text=True)
        destination.write_text(completed.stdout + "\n" + completed.stderr, encoding="utf-8")
        log = str(destination)
        exit_code = completed.returncode
    payload = write_report(args.output, pytest_exit=exit_code, pytest_log=log)
    print(payload["verdict"])
    for name, item in payload["gates"].items():
        print(f"{name} {item['status']}")
    if payload["software_problems"]:
        for problem in payload["software_problems"]:
            print("software:", problem)
    return 0 if verdict_satisfies(payload["verdict"], args.require) else 1


if __name__ == "__main__":
    raise SystemExit(main())
