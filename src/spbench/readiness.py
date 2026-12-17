"""Acceptance gates that can be judged on this machine. GPU gates stay NOT_RUN or BLOCKED."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

from spbench.config import load_config
from spbench.correctness import cuda_adapter_status
from spbench.hardware import detect_hardware
from spbench.revision import head_commit, running_commit_contains

REQUIRED_ANCESTOR = "20f8b9ec4691a5b2517857411048d3c522388887"


def _gate(status: str, evidence: str, action: str = "") -> dict[str, str]:
    item = {"status": status, "evidence": evidence}
    if action:
        item["action"] = action
    return item


def assess(*, pytest_passed: bool | None) -> dict[str, Any]:
    hardware = detect_hardware()
    cuda = bool(hardware["cuda_available"])
    gpu_count = int(hardware["cuda_device_count"])
    commit = head_commit()
    config_ok = True
    config_error = ""
    try:
        load_config("configs/benchmark.yaml")
    except Exception as exc:
        config_ok = False
        config_error = f"{type(exc).__name__}: {exc}"
    ancestor_ok = running_commit_contains(REQUIRED_ANCESTOR)
    if pytest_passed is True:
        g1 = _gate("PASS", "pytest was reported passed by the caller")
    elif pytest_passed is False:
        g1 = _gate("FAIL", "pytest was reported failed by the caller", "Fix the failing tests and rerun.")
    else:
        g1 = _gate(
            "NOT_RUN",
            "This process did not execute pytest.",
            "Run .venv/bin/python -m pytest -q and record the exit code.",
        )
    if not cuda:
        distributed = _gate(
            "BLOCKED",
            "CUDA is not available in this process.",
            "Run the NCCL smoke and the length-128 pilots on the GPU server.",
        )
    elif gpu_count < 2:
        distributed = _gate(
            "BLOCKED",
            f"CUDA device count is {gpu_count}.",
            "Use a machine with at least two NVIDIA GPUs.",
        )
    else:
        distributed = _gate(
            "NOT_RUN",
            f"{gpu_count} CUDA devices are visible. Numerical and NCCL checks have not been recorded by this process.",
            "Run notebooks/05_server_gpu_steps.ipynb from the top.",
        )
    usp = _gate(
        "BLOCKED" if gpu_count < 4 else "NOT_RUN",
        "Genuine USP needs four GPUs and a passing CUDA correctness check.",
        "Run the USP cell only after four GPUs are visible and yunchang imports.",
    )
    report = {
        "host": platform.platform(),
        "git_commit": commit,
        "required_ancestor": REQUIRED_ANCESTOR,
        "required_ancestor_present": ancestor_ok,
        "config_loads": config_ok,
        "config_error": config_error,
        "cuda_adapter": cuda_adapter_status(),
        "gates": {
            "G0": _gate(
                "PASS" if commit and ancestor_ok and config_ok else "FAIL",
                f"HEAD={commit}; ancestor {REQUIRED_ANCESTOR} present={ancestor_ok}; config_loads={config_ok}",
            ),
            "G1": g1,
            "G2": _gate(
                "NOT_RUN" if cuda else "BLOCKED",
                "Single-GPU baseline evidence from Colab is historical and is not re-measured here.",
                "Re-run notebook 02 only when a new single-GPU measurement is required.",
            ),
            "G3": distributed,
            "G4": usp,
            "G5": _gate(
                "NOT_RUN",
                "No device trace from this process.",
                "Run nsys only after a timed configuration succeeds.",
            ),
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
    if "FAIL" in statuses:
        verdict = "NOT_READY"
    elif report["gates"]["G3"]["status"] == "PASS" and report["gates"]["G4"]["status"] == "PASS":
        verdict = "GPU_PILOT_VALIDATED"
    else:
        verdict = "SOFTWARE_READY_FOR_GPU_VALIDATION" if report["gates"]["G1"]["status"] == "PASS" else "NOT_READY"
    report["verdict"] = verdict
    return report


def write_report(path: str | Path, pytest_passed: bool | None) -> dict[str, Any]:
    payload = assess(pytest_passed=pytest_passed)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the local readiness gates.")
    parser.add_argument("--output", default="reports/generated/readiness.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pytest-passed", action="store_true")
    group.add_argument("--pytest-failed", action="store_true")
    args = parser.parse_args(argv)
    if args.pytest_passed:
        recorded = True
    elif args.pytest_failed:
        recorded = False
    else:
        recorded = None
    payload = write_report(args.output, recorded)
    print(payload["verdict"])
    for name, item in payload["gates"].items():
        print(f"{name} {item['status']}")
    return 0 if payload["gates"]["G0"]["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
