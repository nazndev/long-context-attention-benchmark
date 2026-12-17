# Pre-experiment audit

Audit base: commit `20f8b9ec4691a5b2517857411048d3c522388887` on `fix/distributed-runner-failure-handling`. This file records what that commit already did and what this branch changes. It is not a measurement report.

## Already present

- CPU schedules for Ring, DistFlashAttn, Ulysses, and USP, checked against dense FP32 attention.
- Rejection of odd DistFlashAttn world sizes, illegal local alignment, and `basic` plus `ring_low`.
- Single-GPU SDPA baseline with FP16 forced below compute capability 8.0.
- Colab T4 measurements kept as historical evidence, not re-labeled.
- Kaggle two-T4 run that saw both GPUs and skipped Ring because `ring_flash_attn` was absent.
- Result schema version 2, rank-wise JSONL, and plot refusal of non-measured rows.
- DistFlashAttn license gate. The code is not vendored.
- Gloo process-group smoke, separate from NCCL.

## Gaps at that commit

| ID | Severity | Where | Gap | Change on this branch |
| --- | --- | --- | --- | --- |
| A1 | P0 | `benchmark.run_worker` | CUDA device was chosen with `rank % device_count` after `init_process_group`. | Device is chosen from `LOCAL_RANK` and set before NCCL init. |
| A2 | P0 | `distributed_smoke.py` | Only Gloo. No NCCL barrier, all-reduce, all-gather, all-to-all, or ring send/recv. | `python -m spbench.nccl_smoke` under torchrun. On this Mac it returns BLOCKED. |
| A3 | P1 | `benchmark._call_adapter` | Ulysses and USP modules were constructed inside every timed step. | `_prepared_forward` builds them once. DistFlashAttn calls `initialize_distributed` once. |
| A4 | P1 | server notebook | Commit mismatch was only printed. Two-node runs were labeled one node. DistFlashAttn length 128 is illegal for two GPUs. | The notebook raises when HEAD does not contain `20f8b9e`. Two-node sets `SPBENCH_NODES=2`. DistFlashAttn starts at length 256. |
| A5 | P1 | correctness | No shared error helper, and no explicit BLOCKED status when CUDA is absent. | `spbench.correctness`. CUDA adapter execution stays BLOCKED on this Mac. |
| A6 | P2 | readiness | No machine-readable gate file. | `python -m spbench.readiness`. G3–G7 are not marked PASS here. |

## Not claimed

No new GPU timing, overlap percentage, PCIe label, or 100 GbE label was produced on this branch. Candidate package versions for FlashAttention remain unverified until a compute-capability 8.0 or newer GPU imports them.
