"""Report the interpreter that would be used on a GPU server.

Import checks on a Mac are not compatibility results. Candidate pins stay labeled
unvalidated until a CUDA machine imports them.
"""

from __future__ import annotations

import importlib
import json
import sys
from typing import Any

CANDIDATE_PINS = {
    "ring_flash_attn": "0.1.8",
    "yunchang": "0.6.4",
    "deepspeed": "unpinned candidate",
    "triton": "the build shipped with the server PyTorch",
    "flash_attn": "the private API required by ring-flash-attention 0.1.8",
}


def server_stack_report() -> dict[str, Any]:
    import torch

    cuda = bool(torch.cuda.is_available())
    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": cuda,
        "nccl_available": bool(torch.distributed.is_nccl_available()),
        "driver_check": "BLOCKED" if not cuda else "NOT_RUN",
        "compiler_check": "NOT_RUN",
        "packages": {},
        "candidate_pins": CANDIDATE_PINS,
        "validated_on_this_machine": False,
        "cpu_lockfile": "requirements-cpu-dev.txt must not be installed on a GPU machine",
    }
    for name in CANDIDATE_PINS:
        try:
            module = importlib.import_module(name)
        except Exception as exc:
            report["packages"][name] = {
                "import": False,
                "compatible": "NOT_VALIDATED",
                "reason": type(exc).__name__,
            }
            continue
        report["packages"][name] = {
            "import": True,
            "version": getattr(module, "__version__", None),
            "compatible": "NOT_VALIDATED",
        }
    flash = report["packages"].get("flash_attn", {})
    if flash.get("import"):
        try:
            interface = importlib.import_module("flash_attn.flash_attn_interface")
            flash["private_forward"] = hasattr(interface, "_flash_attn_forward")
            flash["private_backward"] = hasattr(interface, "_flash_attn_backward")
        except Exception as exc:
            flash["private_api"] = f"NOT_VALIDATED ({type(exc).__name__})"
    else:
        flash["private_api"] = "NOT_VALIDATED"
    return report


def main() -> int:
    print(json.dumps(server_stack_report(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
