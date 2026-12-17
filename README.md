# Long-sequence attention benchmark

CSE598/EEE589 Project 05. Compare Ring Attention, DistFlashAttn, DeepSpeed Ulysses, and Unified Sequence Parallelism on long causal sequences. The experiment definition that belongs in the repository is `configs/benchmark.yaml`.

## Current validation and measurement status

- CPU validation is complete; see `STATUS.md` for the latest test results.
- A single-GPU Tesla T4 FP16 SDPA baseline was measured for sequence lengths 1024, 2048, 4096, 8192, and 16384, in forward and forward-plus-backward phases.
- No OOM occurred within that tested range. Since 16384 is the configured single-GPU grid limit, capacity is **censored at the grid limit**, not a hardware maximum.
- The saved historical T4 output warns that the memory-efficient SDPA kernel was runtime-disabled. Those archived timings remain measured SDPA results, but their exact backend is unverified; they must not be described as verified memory-efficient SDPA.
- New runs verify the observed PyTorch ATen SDPA dispatch operator. If the selected backend cannot be verified, timings are withheld or an explicit verified fallback is recorded.
- Ring Attention, DistFlashAttn, DeepSpeed Ulysses, and USP still require distributed GPU measurements. The distributed benchmark is not complete.

`reports/preliminary_findings.md` separates analytical checks, measured evidence, and pending work.

## Run notebooks 01 and 02 on a fresh Colab GPU runtime

All four Colab notebooks use the same immutable source commit pin: `0930053f128229254d8b4609429c83e6ea1313fe`. Setup checks out that exact commit, verifies `HEAD`, and prints it; source archives without Git metadata are rejected because their revision cannot be verified. Publish the feature branch containing this commit before running the notebooks from Colab so `origin` can fetch the pinned revision.

### Notebook 01

1. In Colab, open `notebooks/01_colab_setup_and_preliminary.ipynb` from GitHub.
2. **Runtime → Change runtime type → GPU → Save.**
3. **Runtime → Run all.** Do not edit the configuration cell.
4. Download the evidence ZIP from the last cell before the session ends.

The installer keeps the PyTorch that is already in the runtime. If that PyTorch is missing, the notebook stops. It does not install a CPU wheel over a CUDA runtime, and it does not install `requirements-cpu-dev.txt`.

### Notebook 02

Use a new runtime so the baseline does not depend on notebook 01's kernel state.

1. Open `notebooks/02_colab_single_gpu_baseline.ipynb` from GitHub in a new runtime.
2. **Runtime → Change runtime type → GPU → Save.**
3. **Runtime → Run all.** Do not edit the configuration cell.
4. Download the baseline ZIP from the last cell.

Notebook 02 prints the GPU name, architecture, total/free memory, native BF16 hardware capability, and PyTorch BF16 operation support separately. A T4 uses FP16. New SDPA runs require a profiler-visible ATen dispatch operator. Forward and forward-plus-backward run in separate subprocesses for lengths 1024, 2048, 4096, 8192, and 16384; the configured three independent repetitions use unique run IDs, and warmups remain separate from measured iterations. An out-of-memory failure is preserved and stops further lengths in that phase. If every length finishes, the manifest records a tested upper bound and does not call it the hardware maximum. Figures summarize complete successful runs and withhold failures or incomplete rank groups.

Bring those downloaded ZIPs back. They are the preliminary empirical findings for the multi-GPU request. This Mac cannot produce them.

Notebook 03 launches `torchrun` only when its combined GPU-count and dependency gate is open. Two Colab tabs are not a 100 Gb Ethernet experiment. Notebook 04 separates single-GPU from distributed figures and only plots complete, comparable `origin=measured` results with `status=success`.

## Local CPU checks

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch pyyaml pandas matplotlib pytest nbformat nbclient ipykernel jupyter
.venv/bin/python -m pip install -e .
.venv/bin/python -m pytest -q
.venv/bin/python -m spbench.sweep --config configs/benchmark.yaml --dry-run \
  --include-hypothetical-plan --output results/processed/dry_run_matrix.json
.venv/bin/python -m spbench.benchmark --method ring --seq-len 4096 --phase forward_backward
```

The benchmark command exits 2 on this machine and writes a blocked record if `--output` is set. It does not fall back to dense attention.

## Server commands, after approval

```bash
bash scripts/preflight.sh
bash scripts/run_single_node.sh
```

`run_single_node.sh` exits 2 when `nvidia-smi` is missing. The two-node script also requires `MASTER_ADDR`, `MASTER_PORT`, `NODE_RANK`, and `NCCL_SOCKET_IFNAME`.

For configured independent repetitions on one node, use
`python -m spbench.distributed_repeats --nproc-per-node=2 --method ring --seq-len 4096 --phase forward_backward`.
The command runs repetitions sequentially and records failed or incomplete attempts without including
them in successful summaries. Multi-node repetitions are not orchestrated; the existing direct
`torchrun --nnodes=2` command remains available for a single run.

Details, licenses, and the commit pins are in `docs/upstream_audit.md` and `docs/reproducibility.md`.

The Linux GPU sequence is `notebooks/05_server_gpu_steps.ipynb` and `docs/gpu_server_runbook.md`. NCCL checks use `python -m spbench.nccl_smoke` under torchrun. The Gloo module `spbench.distributed_smoke` is not that check. Local readiness, including gates that stay blocked without a GPU, is `python -m spbench.readiness`.
