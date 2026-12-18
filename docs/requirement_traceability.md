# Requirement traceability

| Requirement | Software | Evidence still required on hardware |
| --- | --- | --- |
| T1 Ring, DistFlashAttn, Ulysses from 2 GPUs until memory stops the run | Adapters, `spbench.benchmark`, capacity labels | Timed JSONL and a confirmed OOM or a censored grid |
| T2 One server and two servers on 100 Gb Ethernet, with throughput, memory, and overlap | `SPBENCH_NODES`, Nsight command, overlap arithmetic | `nvidia-smi topo`, link speed, NCCL path, traces |
| T3 Genuine USP and causal imbalance | Degree checks, zigzag pair counts, USP adapter | Four-GPU CUDA check and per-rank kernel time |
| Plots | `spbench.plots` refuses non-measured rows | Figures drawn from the server JSONL |
| Decision guide | `reports/decision_guide.md` states that no method is selected | Measured comparisons before any choice |
| Kaggle two-T4 check | `notebooks/03_kaggle_two_gpu.ipynb` | Already run: two T4s visible, Ring worker skipped |

| Corrective pass | What the software now does | What is still not evidence |
| --- | --- | --- |
| All-to-all | `repeated_all_to_all_expected` and `tagged_receive_vector`. Two-rank and four-rank Gloo runs exercise the same function as the NCCL smoke. A forced bad exchange fails every rank. | Gloo JSON sets `nccl_validated` false. NCCL PASS requires the server smoke report. |
| Server notebook | `notebooks/05_server_gpu_steps.ipynb` is parsed, validated, and compiled. The revision import is after install. Outputs use a per-attempt directory. A failed step sets `failed`. | The notebook has not been executed on the server. |
| CUDA correctness | `spbench.cuda_correctness` runs the benchmark adapters, reconstructs global order, and compares output, dQ, dK, and dV with the dense FP32 reference. The benchmark rejects a measurement with no matching success report. | On this Mac the module returns BLOCKED. No adapter was executed. |
| Server environment | `scripts/prepare_server_env.sh` exits 2 without CUDA and refuses `requirements-cpu-dev.txt`. Candidate pins are labeled `NOT_VALIDATED`. | No server interpreter has been checked. |
| Pilots | `spbench.sweep --execute` requires `--authorize` and refuses a selection larger than `--max-launches` (default 1). | No pilot was launched. The dry-run has no planned distributed case on this host. |
| Profiling | Synthetic interval documents report overlap, exposed communication, and rank imbalance, and are marked ineligible for throughput plots. | `nsys` classification is NOT_RUN. |
| Metadata | Transport stays null unless a topo or ethtool capture is supplied. Plots group by placement and attention backend when those columns exist. | PCIe and 100 GbE are not verified. |
| Readiness | The verdict reads software checks, a pytest log, and its exit code. A missing log is NOT_READY and the process exits 1. | G3–G7 stay BLOCKED or NOT_RUN. |

Gates G3 through G7 in `reports/generated/readiness.json` stay blocked or not run until those hardware rows exist.
