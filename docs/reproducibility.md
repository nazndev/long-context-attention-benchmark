# Reproducibility

## What was executed in Phase 1

Host: Apple M4, macOS, no `nvidia-smi`, no CUDA device. PyTorch MPS can see the Apple GPU. Timed baselines do not use it.

Development environment, created in `.venv` and not installed onto Colab:

- Python 3.12
- torch 2.15.0, macOS arm64 wheel, CUDA build absent, `torch.distributed.is_nccl_available()` is false
- pytest 9.2.0, pandas 3.1.1, matplotlib 3.11.2, PyYAML 6.0.4, nbformat 5.11.1

The full pin of that environment is `requirements-cpu-dev.txt`. Installing it on Colab or on a Linux GPU server would replace the CUDA build of PyTorch. Do not do that.

Commands that were run from the repository root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch pyyaml pandas matplotlib pytest nbformat nbclient ipykernel jupyter
.venv/bin/python -m pip install -e .
.venv/bin/python -m pytest -q
.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 -m spbench.distributed_smoke
bash scripts/preflight.sh
.venv/bin/python -m spbench.sweep --config configs/benchmark.yaml --dry-run --include-hypothetical-plan --output results/processed/dry_run_matrix.json
```

`pytest` is the authority for the CPU checks. The Gloo smoke test starts two processes, barriers, and destroys the process group. It does not measure NCCL. `preflight.sh` records that `nvidia-smi` is absent and does not label a network interface.

Notebook execution status is in `STATUS.md`. A notebook cell that did not run on Colab is not described as a Colab result.

## Fresh Google Colab runtime

The Colab, Kaggle, and results notebooks share immutable full-SHA source pin `92b4f2485a824597235bdd17c3c9d6b542a4a998`. Their setup cells fetch the repository, check out that exact commit detached from any branch, compare `HEAD` with the pin, and print the verified source SHA. Result rows record the source commit; single-GPU baseline rows also record the source-tree hash. A ZIP without `.git` metadata or a local directory at a different commit is rejected rather than silently attributed to the pinned source. Publish the feature branch containing this commit before running from Colab; until then the remote cannot fetch the pin.

1. Open the notebook from this repository in Colab.
2. **Runtime → Change runtime type → GPU → Save.**
3. Keep the repository URL and source pin unchanged.
4. **Runtime → Run all.**
5. Download the evidence archive before the runtime is deleted.

Run Notebook 01, then Notebook 02, in separate fresh runtimes. Notebook 02 is the single-GPU baseline. If the runtime has no CUDA device, its manifest says `skipped_no_cuda` and it writes no throughput. Its fresh runs profile the selected scoped SDPA backend and require an expected ATen dispatch operator; otherwise the timing is withheld or an explicit verified fallback is recorded.

Notebooks 03 and 04 are safe to open. Notebook 03 starts `torchrun` only when at least two CUDA devices are visible and the upstream import succeeds. Two Colab sessions are not a two-server Ethernet experiment.

The first code cells call `scripts/colab_bootstrap.py`. That installer runs `pip install -e . --no-deps` and then installs PyYAML, pandas, and matplotlib. If PyTorch is already importable, it is not upgraded.

## GPU server, after access is approved

Do not run the Mac lockfile. On the server:

```bash
bash scripts/preflight.sh
python -m torch.utils.collect_env
```

Record the driver, CUDA, NCCL, and `nvidia-smi topo -m` output in a new `environment.yaml` based on `configs/environment.example.yaml`. Set `NCCL_SOCKET_IFNAME` explicitly for any cross-node job. Do not force `NCCL_P2P_DISABLE`, `NCCL_IB_DISABLE`, or a GID index unless the topology check says so, and keep the same values for every method in one comparison.

Install the audited upstream commits only after checking that FlashAttention’s private API still matches ring-flash-attention 0.1.8 and yunchang 0.6.4. Pin whatever combination actually imports, and keep DistFlashAttn in its own checkout because it has no license file and is not packaged.

Then:

```bash
torchrun --standalone --nproc-per-node=2 -m spbench.benchmark \
  --method ring --seq-len 4096 --phase forward_backward
```

For sequential single-node independent repetitions, use the orchestration command below. It reads
`independent_repeats` from the configuration, assigns each run a distinct ID shared by its ranks,
waits for one `torchrun` attempt to finish before launching the next, and withholds failed or
incomplete repetitions:

```bash
python -m spbench.distributed_repeats --nproc-per-node=2 \
  --method ring --seq-len 4096 --phase forward_backward
```

The orchestration timeout defaults to 3600 seconds per repetition and the process-cleanup grace
period defaults to 5 seconds; override them with `--orchestration-timeout-seconds` and
`--cleanup-grace-seconds`. On timeout, the runner signals the POSIX process group, reaps the
launcher, and escalates to SIGKILL if needed. Partial rank JSONL files are preserved and reported
with per-file parsing/validation errors. A repetition is successful only when every expected rank
has exactly one matching output file and complete measured iterations; otherwise its attempt is
failed or incomplete and is excluded from successful summaries. If process-tree cleanup cannot be
confirmed, later repetitions are not launched.

This orchestrator intentionally supports one node only. It does not start multiple nodes or assume
SSH, a shared filesystem, or a rendezvous service. For a multi-node experiment, the existing
`torchrun --nnodes=2` command remains a supported single-run interface; independent multi-node
repetition scheduling must be coordinated by the approved server environment.

On the macOS development host, the generic `torchrun --standalone` Gloo smoke command stalled while
logging IPv6 reverse-lookup warnings. The following explicit loopback invocation completed the
two-rank Gloo lifecycle smoke test; it is not GPU or NCCL validation:

```bash
GLOO_SOCKET_IFNAME=lo0 python -m torch.distributed.run \
  --nnodes=1 --node-rank=0 --nproc-per-node=2 \
  --master-addr=127.0.0.1 --master-port=29617 \
  -m spbench.distributed_smoke
```

Profiling, only after a timed configuration has succeeded, and only with `nsys profile --help` checked on that machine:

```bash
nsys profile --trace=cuda,nvtx,nccl --cuda-trace-scope=process-tree \
  --output=traces/host0_ring \
  torchrun --standalone --nproc-per-node=2 -m spbench.benchmark \
  --method ring --seq-len 4096 --phase forward_backward
```

The trace file must be unique per host. Profiling runs are not the timing runs.

## Result rules

- JSONL fields that were not measured are `null`. They are not zero.
- `origin=measured` is required before a figure is written under `results/figures/measured`.
- CPU schedule checks and the analytical imbalance figure are not measurements.
- BF16 and FP16 stay in separate tables.
- A shorter successful length is not reported as the hardware maximum. See `spbench.capacity`.
- Baseline warmup iterations and independent subprocess repetitions have distinct labels; each repetition gets a unique run ID. Summaries report per-run median/p95 and variability without pooling GPU models, dtypes, phases, or backends.
- Distributed summaries require one successful row per rank for every iteration and use the maximum rank step time and maximum per-GPU peak memory. Incomplete rank groups and runs with a failure/OOM are withheld.
- Comparison identity includes GPU model/architecture, PyTorch and CUDA build/runtime, driver/NCCL versions when available, dependency versions, upstream commits, source-tree and configuration hashes, dtype, and verified SDPA backend metadata.
- The saved historical T4 output predates backend verification and warns that memory-efficient SDPA was disabled. Its measurements remain historical evidence, but its exact backend is unverified.
