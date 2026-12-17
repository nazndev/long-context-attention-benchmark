# Requirement traceability

| Requirement | Software | Evidence still required on hardware |
| --- | --- | --- |
| T1 Ring, DistFlashAttn, Ulysses from 2 GPUs until memory stops the run | Adapters, `spbench.benchmark`, capacity labels | Timed JSONL and a confirmed OOM or a censored grid |
| T2 One server and two servers on 100 Gb Ethernet, with throughput, memory, and overlap | `SPBENCH_NODES`, Nsight command, overlap arithmetic | `nvidia-smi topo`, link speed, NCCL path, traces |
| T3 Genuine USP and causal imbalance | Degree checks, zigzag pair counts, USP adapter | Four-GPU CUDA check and per-rank kernel time |
| Plots | `spbench.plots` refuses non-measured rows | Figures drawn from the server JSONL |
| Decision guide | `reports/decision_guide.md` states that no method is selected | Measured comparisons before any choice |
| Kaggle two-T4 check | `notebooks/03_kaggle_two_gpu.ipynb` | Already run: two T4s visible, Ring worker skipped |

Gates G3 through G7 in `reports/generated/readiness.json` stay blocked or not run until those hardware rows exist.
