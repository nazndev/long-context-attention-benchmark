# Long-sequence attention benchmark

CSE598/EEE589 Project 05. Compare Ring Attention, DistFlashAttn, DeepSpeed Ulysses, and Unified Sequence Parallelism on long causal sequences. The experiment definition that belongs in the repository is `configs/benchmark.yaml`.

## Current validation and measurement status

- CPU validation is complete; see `STATUS.md` for the latest test results.
- A single-GPU Tesla T4 FP16 SDPA baseline was measured for sequence lengths 1024, 2048, 4096, 8192, and 16384, with three independent repeats. The paper table uses the median of the repeat medians. Capacity is censored at that grid limit, not a hardware maximum.
- Kaggle, two Tesla T4s, commit `a10eb51ac30a8620e86e6423515e1743b203d923`: NCCL smoke passed, and FP16 DeepSpeed Ulysses correctness plus small forward and forward-backward timings passed at lengths 128, 256, and 512. Those lengths are overhead-bound. That is not the bf16 research grid.
- `reports/available_hardware_findings.md` records the re-analysis. Longer Colab and Kaggle grids are prepared and have not been re-run yet.
- Ring Attention, DistFlashAttn, USP, Nsight overlap, and two-server 100 Gb Ethernet have not passed.

`reports/preliminary_findings.md` and `reports/available_hardware_findings.md` separate analytical checks, measured evidence, and pending work.

## Run notebooks 01 and 02 on a fresh Colab GPU runtime

Colab, Kaggle, and the server notebook pin the immutable implementation commit `92b4f2485a824597235bdd17c3c9d6b542a4a998`. Setup checks out that commit, verifies `HEAD`, and prints it. Do not replace the pin with a branch name.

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

Notebook 02 prints the GPU name, architecture, total/free memory, native BF16 hardware capability, and PyTorch BF16 operation support separately. A T4 uses FP16. New SDPA runs require a profiler-visible ATen dispatch operator. Forward and forward-plus-backward run in separate subprocesses for lengths 128, 256, 512, 1024, 2048, 4096, 8192, 16384, and 32768; the configured three independent repetitions use unique run IDs, and warmups remain separate from measured iterations. Correctness is checked at 128, 256, 512, 1024, and 2048 and written into the ZIP. An out-of-memory failure is preserved and stops further lengths in that phase. If every length finishes, the manifest records a tested upper bound and does not call it the hardware maximum. Figures summarize complete successful runs and withhold failures or incomplete rank groups.

Bring those downloaded ZIPs back. They are the single-GPU measurements. This Mac cannot produce them.

## Run the Kaggle two-GPU notebook

1. Open `notebooks/03_kaggle_two_gpu.ipynb` on Kaggle, or upload that file.
2. Set **Accelerator** to **GPU T4 x2**.
3. Turn **Internet** on. The notebook clones the pinned commit from GitHub.
4. **Run all.** Do not edit the configuration cell.
5. Download `kaggle_two_gpu_evidence_*.zip` from the working directory before the session ends.

The notebook stops unless two GPUs are visible. It keeps Kaggle's CUDA PyTorch, runs the NCCL check, times a single-GPU FP16 baseline on GPU 0 of the same machine, then runs FP16 Ulysses correctness and three timing repeats through length 8192. A length is timed only after correctness at that length passes. Ring Attention is not replaced on compute capability 7.5.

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

## GPU server pilot

Clone the release tag. Do not install `requirements-cpu-dev.txt`.

```bash
git clone https://github.com/nazndev/long-context-attention-benchmark.git
cd long-context-attention-benchmark
git checkout v1.0.0-gpu-pilot
bash scripts/prepare_server_env.sh
PRECISION=fp16 METHOD=ulysses NPROC=2 SEQ=128 PHASE=forward bash scripts/run_gpu_pilot.sh
```

`scripts/run_gpu_pilot.sh` checks CUDA PyTorch, records `nvidia-smi` and topology, runs the NCCL smoke, runs correctness, and only then times one case. It does not start the full matrix. Two-GPU, four-GPU, and two-server commands are in `docs/gpu_server_runbook.md`.

`scripts/run_single_node.sh` and `python -m spbench.sweep --execute` are not the first command. The sweep refuses a selection larger than `--max-launches` (default 1) and refuses multi-node work without `--allow-multi-node` and a real master address. `spbench.distributed_repeats` does not orchestrate multi-node repetitions.

Details and licenses are in `docs/upstream_audit.md` and `docs/reproducibility.md`.
