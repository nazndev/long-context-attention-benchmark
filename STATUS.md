# Requirement traceability

Course: CSE598/EEE589 Project 05. Experiment definition in this repository: `configs/benchmark.yaml`.

Status values: `not_started`, `partial`, `blocked`, `verified`. A blocked or skipped item is not verified. Phase 1 local checks passed. The project is not complete.

The table below reflects the 22 December 2026 submission. The phase logs retain earlier milestones. Local CPU checks used an Apple M4 with Python 3.12 and torch 2.15.0. GPU measurements came from Colab and Kaggle.

## Professor requirements

| ID | Status | Evidence | What is missing |
| --- | --- | --- | --- |
| T1 | partial | FP16 Ulysses ran on two Kaggle T4s through length 8192, with correctness and three timing repeats. Capacity is censored at that approved grid. | Ring and DistFlashAttn GPU timings, 4-GPU and 8-GPU runs, and a confirmed OOM or a longer censored grid. |
| T2 | blocked | One-machine NCCL passed on Kaggle. Ulysses throughput and memory were recorded. `nvidia-smi topo` was not captured, so the machine is not labeled PCIe or NVLink. | Matched PCIe and 100 GbE runs, verified transport, and Nsight traces. |
| T3 | partial | Genuine USP is defined as both degrees greater than 1. CPU checks match dense attention for legal layouts. Zigzag query-owned pairs are exactly balanced. `basic` + `ring_low` is rejected because it is not causal. | A successful 4-GPU (or larger) hybrid run, and measured per-rank kernel time. The pair-count identity is not that measurement. |
| D1 | partial | Scaling figures use the 22 December Colab and Kaggle measurements. Only the single-GPU baseline verified SDPA dispatch at the workload shape. | Comparable results for Ring, DistFlashAttn, and USP. |
| D2 | verified for the available evidence | The [one-page decision guide](reports/decision_guide.pdf) compares one-GPU SDPA and two-GPU Ulysses on the measured Kaggle host. | Recommendations across methods and networks after server runs. |
| P1 | verified for the available hardware | `reports/final_report.pdf` records the CPU checks, the Colab T4 baseline through 32768, and the Kaggle two-GPU Ulysses run. | The assigned multi-GPU server measurements. |

## Phase 1 acceptance

| Check | Status | Evidence |
| --- | --- | --- |
| CPU tests pass | verified | `.venv/bin/python -m pytest -q` → 56 passed after the stability changes. The original 28 are classified in `docs/phase1_technical_review.md`; added tests cover reliability fixes. |
| Dry-run rejects illegal cases | verified | A temporary dry-run (saved historical `results/processed/dry_run_matrix.json` not overwritten) classified: blocked 1144, duplicate 176, rejected 132, hypothetical 1012, planned 0. All 132 rejections are `usp/basic/ring_low`; unapproved DistFlashAttn cases are not promoted to hypothetical. |
| No fabricated GPU results | verified | The only measured GPU rows are the Colab T4 run in `results/baseline_evidence_20261209T092245Z.zip`. Those files are gitignored. No distributed timing was invented. |
| Unresolved dependencies named | verified | `ring_flash_attn`, `lightseq`, `deepspeed`, `yunchang`, and `flash_attn` do not import. LightSeq has no license file. FlashAttention HEAD versus ring-flash-attention 0.1.8 is unresolved. |
| Notebooks valid and statically checked | verified | nbformat validation and Python compilation passed for all code cells in the four updated notebooks. They were not re-executed locally after these edits. |
| Colab package prepared | verified | `python3 scripts/make_colab_package.py` writes `spbench_colab.zip`. It omits `.venv`, `requirements-cpu-dev.txt`, and the internal research plan. |
| Colab GPU execution | partial | Notebook 01 ran on a T4. Notebook 02 measured FP16 SDPA on a Tesla T4 through length 16384 in both phases, with no OOM; capacity is censored at the grid cap. The saved output predates backend verification and warns that memory-efficient SDPA was disabled. | Notebook 03 needs at least two GPUs and was not run. Fresh Notebook 02 runs must verify the ATen operator and execute configured independent repetitions. |

## Commands and results

```text
.venv/bin/python -m pytest -q
56 passed

.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 -m spbench.distributed_smoke
gloo_smoke rank=0 world=2
gloo_smoke rank=1 world=2
exit 0
```

This Gloo run is a process-group lifecycle check. It is not an NCCL measurement.

```text
bash scripts/preflight.sh
nvidia-smi: not installed
ETH_IFACE unset; no interface was labeled 100 Gb Ethernet
log: results/processed/preflight_local.txt

bash scripts/run_single_node.sh
nvidia-smi is missing. Refusing to launch a single-node GPU run.
exit 2
```

CPU FP32 schedule check, \(S=32\), 4 heads, head dimension 8, against a separate softmax. Not a GPU result.

| Check | max abs | relative L2 |
| --- | --- | --- |
| Ring basic, 4 ranks | 2.98e-7 | 1.16e-7 |
| Ring zigzag, 4 ranks | 2.98e-7 | 1.21e-7 |
| Ulysses, 4 ranks | 0 | 0 |
| DistFlashAttn, 4 ranks | 2.98e-7 | 1.16e-7 |
| USP 2×2 ulysses_low basic | 4.17e-7 | 1.23e-7 |
| USP 2×2 ring_low zigzag | 3.58e-7 | 1.14e-7 |

Ulysses is exactly zero because that checker reuses the reference softmax after the all-to-all. The zero means the exchange is bijective, not that a GPU kernel was tested. DistFlashAttn gradients at the same shape: dQ 7.15e-7, dK 3.73e-7, dV 5.96e-7 max abs.

## Notebook cells executed locally

Kernel `spbench-cpu`. No code cell raised.

| Notebook | Result |
| --- | --- |
| `notebooks/01_colab_setup_and_preliminary.ipynb` | Re-ran locally after the Colab fixes. CPU tests passed. Dry-run still has zero planned measured rows. The notebook shipped in `spbench_colab.zip` has no saved outputs, so a Colab run is not confused with this Mac. |
| `notebooks/02_colab_single_gpu_baseline.ipynb` | Colab T4 run on 2026-12-09. FP16, `pytorch_sdpa_mem_efficient`. Both phases succeeded through 16384 with no OOM. Capacity is censored at the grid cap. Archive: `results/baseline_evidence_20261209T092245Z.zip`. |
| `notebooks/03_distributed_gpu_experiments.ipynb` | Earlier local run printed `BLOCKER: fewer than 2 CUDA devices` and did not call torchrun. Not part of the Colab measurement target. |
| `notebooks/04_results_and_decision_guide.ipynb` | Local reload of the T4 ZIP on 2026-12-09. Plotted 100 successful rows. Status file: `reports/generated/decision_guide_status.md`. No method was selected. |

## Phase 1 technical review before Colab

Full classification of the original 28 tests, the CPU-versus-CUDA boundary, and the notebook cell review: `docs/phase1_technical_review.md`. Compatibility, LightSeq's missing license, odd DistFlashAttn GPU counts, and the invalid `basic` + `ring_low` layout: `docs/compatibility_matrix.md`.

Colab changes made after that review:

- The installer keeps the existing PyTorch version and CUDA build. It does not pip-install torch, and it does not install `requirements-cpu-dev.txt`.
- ZIP discovery searches one directory level below the extract root.
- The single-GPU sweep times `forward` and `forward_backward` separately, with a CUDA synchronize before and after each measured iteration.
- Records store GPU name, architecture, total and free memory, dtype, SDPA backend, dependency versions, config SHA-256, source-tree SHA-256, and `git_commit` (null until this directory is a git checkout).
- An OOM in a subprocess stops that phase. A finished grid is stored as `tested_upper_bound` with `maximum_length_claimed: false`.
- Throughput and memory figures are written only from `origin=measured` and `status=success`, separately per phase.

No distributed GPU benchmark was started.

Colab notebook 02 recorded FP16 SDPA timings, memory, and a censored capacity at 16384 on a Tesla T4. Its saved warnings show that the memory-efficient backend was runtime-disabled, so the exact backend is unverified. Pending on the server: every distributed method, both topologies, overlap traces, and the multi-GPU capacity search.

## Later phases

| Phase | Status |
| --- | --- |
| Phase 2 GPU correctness and the small optimizer training check | not_started. Needs at least 2 NVIDIA GPUs. |
| Phase 3 single-node scaling | not_started |
| Phase 4 two-node and genuine USP | not_started. Also needs verified 100 Gb Ethernet. |
| Phase 5 decision guide PDF and final report | not_started. `reports/final_report.md` is a placeholder. |

## Distributed runner failure-handling follow-up

The runner now applies a per-repetition orchestration timeout, terminates the POSIX torchrun process
group, reaps the launcher before checking for remaining ranks, and escalates to SIGKILL if needed.
Rank output files are preserved and validated independently; partial readable records remain
available as evidence, but missing, duplicate, unexpected, malformed, mismatched, or incomplete
rank output prevents that repetition from being summarized as successful. A timeout does not block
the next repetition if cleanup is confirmed. Multi-node repetitions remain unsupported; the
existing multi-node single-run workflow is unchanged.

Checks executed for this follow-up on the macOS CPU-only development host:

| Check | Result |
| --- | --- |
| Full CPU test suite | Passed, including timeout/process cleanup, malformed and incomplete rank output, numeric schema, and single-run CLI coverage. |
| Python compilation | `compileall` passed for `src`, `tests`, and `scripts`. |
| Notebook static validation | All four notebooks passed nbformat validation and Python code-cell syntax parsing. |
| Configuration and benchmark dry-run | Config loaded; dry-run produced blocked 1144, duplicate 176, rejected 132, hypothetical 1012, with no measured GPU rows. |
| Two-rank Gloo smoke test | Passed with explicit IPv4 loopback rendezvous (`GLOO_SOCKET_IFNAME=lo0`). A `--standalone` attempt stalled on this host while logging IPv6 reverse-lookup warnings. This is not NCCL or GPU validation. |

No GPU benchmark, NCCL validation, or performance measurement was run for this follow-up.

## Corrective pass on 2026-12-18

The all-to-all check no longer compares a rank with its own repeated tensor. Two ranks that send `[1, 1]` and `[2, 2]` are expected to receive `[1, 2]`. The tagged payload `1000 * source + destination` is checked by the same function under Gloo and, on the server, under NCCL. Gloo reports `nccl_validated: false`.

`spbench.benchmark` rejects a research measurement unless `results/correctness` contains a matching successful report from `spbench.cuda_correctness`. `--diagnostic` rows are excluded from measured figures. On this Mac, `python -m spbench.cuda_correctness --method ring --seq-len 128` exits 2 with status BLOCKED.

`spbench.sweep --execute` does not launch unless `--authorize` is present, and the default `--max-launches 1` refuses a wider selection. The dry-run was not a launch.

| Check | Result |
| --- | --- |
| `.venv/bin/python -m pytest -q` | Exit 0. 129 tests. Log: `results/processed/pytest_corrective.log`. Includes two-rank and four-rank Gloo collective checks and a negative exchange. |
| `.venv/bin/python -m compileall -q src scripts tests` | Exit 0. |
| Six notebooks: JSON parse, `nbformat.validate`, code-cell `compile` | All passed, including `notebooks/05_server_gpu_steps.ipynb`. |
| `.venv/bin/python -m spbench.sweep --config configs/benchmark.yaml --dry-run --output results/processed/dry_run_corrective.json` | Exit 0. blocked 1144, duplicate 176, rejected 132. No planned row and no launch. |
| `bash scripts/prepare_server_env.sh` | Exit 2. CUDA PyTorch is not available. The CPU lockfile was not installed. |
| Real Nsight classification and NCCL | NOT_RUN / BLOCKED. This host has no NVIDIA GPU. |

`python -m spbench.readiness` exits 1 when no pytest log is supplied. With the log above and exit 0, the software verdict is `SOFTWARE_READY_FOR_GPU_VALIDATION`. G3, G4, G5, G6, and G7 remain BLOCKED or NOT_RUN.

The implementation commit is `07e8a4fba5bfe8d951d74e75bcafd9cd5e5f3d46`. Notebooks pin that commit from `0cf173b76b95c4103dfa869cfe794aca3655a69d`. `reports/generated/readiness.json` was generated at `0cf173b` after the pin, from `results/processed/pytest_corrective.log` with pytest exit 0. Notebook JSON, nbformat validation, and code-cell compilation were repeated after that pin commit.

## Kaggle two-GPU NCCL check on 2026-12-18

Kernel `mdnazmulhasannazim/03-kaggle-two-gpu` version 5 finished with status COMPLETE. Source commit `07e8a4fba5bfe8d951d74e75bcafd9cd5e5f3d46`. The session kept PyTorch `2.11.0+cu130`. Two Tesla T4 GPUs were visible, each compute capability 7.5 and 14911 MiB. `spbench.nccl_smoke` returned 0. `nccl-overall.json` records `backend=nccl`, `world=2`, `status=PASS`, `nccl_validated=true`. Both ranks passed all-reduce, all-gather, tagged all-to-all, the repeated all-to-all, and ring point-to-point. NCCL initialized rank 0 on cudaDev 0 and rank 1 on cudaDev 1, then selected SHM/direct between those devices. This is one Kaggle machine, not a 100 Gb Ethernet result, and it is not an attention timing.

The optional FP16 Ulysses correctness attempt installed DeepSpeed 0.20.3 without changing the PyTorch identity and then exited 1. DeepSpeed 0.20.3 required its own process-group initialization. Ring Attention, DistFlashAttn, and USP were not started. Evidence: `results/kaggle_nccl_download/kaggle_two_gpu_evidence_20261218T042341Z.zip`.

## Kaggle FP16 Ulysses on 2026-12-18

DeepSpeed 0.20.3 `get_world_size` asserts that `deepspeed.comm.init_distributed` has run, even when a process group object is passed. That call, made after torchrun has already created the NCCL group, attaches a TorchBackend and does not call `torch.distributed.init_process_group` again. Kernel version 6 checked out `7a7b9cc` and passed NCCL and FP16 Ulysses correctness, then failed while writing timing rows because the CUDA UUID object was not JSON. No throughput was saved from that attempt. Evidence remains in `results/kaggle_ulysses_20261218/`.

Kernel `mdnazmulhasannazim/03-kaggle-two-gpu` version 7 then checked out `a10eb51ac30a8620e86e6423515e1743b203d923` on a fresh session. PyTorch stayed `2.11.0+cu130`. Two Tesla T4 GPUs, compute capability 7.5, were visible. NCCL smoke returned 0 with `nccl_validated: true`. BF16 was not run. DistFlashAttn and USP were not run. `ring-flash-attn==0.1.8` has a pure-Python wheel for this interpreter and was not installed; the run is BLOCKED because FlashAttention kernels need compute capability 8.0 or newer.

FP16 Ulysses correctness returned 0 at lengths 128, 256 and 512. Output, dQ, dK and dV were finite, within the 0.05 absolute tolerance against dense FP32, and the causal check passed. The optimizer step changed a parameter. These rows use attention backend `pytorch_sdpa`.

The small benchmark then ran 5 warmups and 10 measured iterations for forward and forward-backward at those three lengths only. Median global tokens/s, using the maximum rank step, and peak memory on each rank:

| Length | Phase | Median tokens/s | Peak allocated MiB | Peak reserved MiB |
| --- | --- | --- | --- | --- |
| 128 | forward | 82251.4 | 2.50 | 4 |
| 128 | forward-backward | 36875.8 | 3.77 | 6 |
| 256 | forward | 98551.8 | 5.00 | 6 |
| 256 | forward-backward | 75420.5 | 7.53 | 28 |
| 512 | forward | 323487.3 | 10.00 | 10 |
| 512 | forward-backward | 129315.6 | 15.07 | 36 |

Both ranks recorded the same peaks on this run. This is not a full matrix, not BF16, not Ring Attention, and not a two-server result. Archive: `results/kaggle_ulysses_v7/kaggle_two_gpu_evidence_20261218T044029Z.zip`.

Forward step time on that pilot was 1.556 ms at length 128, 2.598 ms at 256, and 1.583 ms at 512. Throughput rose mainly because each step carried more tokens. The output and dQ maximum absolute errors match the 18 December Colab single-GPU FP16 comparison at the same lengths. Colab and Kaggle are different hosts, so that match is not a speedup measurement. The re-analysis is in `reports/available_hardware_findings.md`. Longer Kaggle lengths, three timing repeats, and a same-machine single-GPU baseline are prepared in the notebooks and have not been run yet.

## Available-hardware re-analysis on 2026-12-22

`.venv/bin/python -m pytest -q` passed 144 tests. The new tests cover the chunked float32 reference, causal FLOP counts, analytical communication bytes, assigned-shape CPU schedules, and across-repeat summaries.

The Colab table now uses the median of the three repeat medians. Forward length 8192 is 350,032 tokens/s, not the pooled 387,685. Derived TFLOP/s uses the causal multiply-add convention and the measured step time. It is not a profiler FLOP count.

## 22 December 2026 GPU measurements and submission report

Notebook 01 produced `results/phase1_evidence_20261222T081432Z.zip`. Notebook 02 produced `results/baseline_evidence_20261222T084402Z.zip`: one Colab Tesla T4, PyTorch 2.14.1+cu130, FP16, verified operator `aten::_scaled_dot_product_efficient_attention`, lengths 128 through 32768, three repeats, capacity censored at 32768.

The first Kaggle session of that day, `results/kaggle_ulysses_20261222/kaggle_two_gpu_evidence_20261222T092928Z.zip`, timed Ulysses through length 4096 and recorded return code 1 at the length-8192 correctness launch. The complete rerun is `results/kaggle_ulysses_20261222_rerun/kaggle_two_gpu_evidence_20261222T104755Z.zip`. That session used commit `92b4f2485a824597235bdd17c3c9d6b542a4a998`, two Tesla T4s, and PyTorch 2.11.0+cu130. NCCL passed. The same-machine single-GPU baseline completed through length 16384. Ulysses correctness returned 0 through length 8192. All 42 timing cases returned 0.

The submission report is `reports/final_report.pdf`. The decision guide is `reports/decision_guide.pdf`. The recommendations compare only Kaggle SDPA and validation-enabled Ulysses. Ring Attention, DistFlashAttn, USP, Nsight overlap, and two-server 100 Gb Ethernet remain unmeasured. See `reports/SUBMISSION.md` for the independent verification procedure and launcher provenance.
