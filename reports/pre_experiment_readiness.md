# Pre-experiment readiness

Host: macOS, no CUDA device. Verdict: **SOFTWARE_READY_FOR_GPU_VALIDATION**.

This verdict means the CPU checks and the server entry points are in place. It does not mean a multi-GPU pilot has passed.

| Gate | Status | Note |
| --- | --- | --- |
| G0 Repository | PASS | Config loads. HEAD contains `20f8b9e`. |
| G1 CPU tests | PASS | `python -m pytest -q` exited 0 on this Mac after the launch-path changes. |
| G2 Single GPU | BLOCKED | Not re-run here. The Colab T4 FP16 baseline remains historical evidence. |
| G3 Two GPU | BLOCKED | No CUDA device. NCCL smoke returns BLOCKED on this Mac. |
| G4 USP | BLOCKED | Four GPUs are not visible. |
| G5 Profiling | NOT_RUN | No device trace. |
| G6 Network | BLOCKED | No verified PCIe or 100 Gb Ethernet record from this process. |
| G7 Full matrix | BLOCKED | Waits on G3–G6. |

Machine-readable copy: `reports/generated/readiness.json`.

The first commands on the GPU server are in `docs/gpu_server_runbook.md`.
