# GPU server runbook

Use the `fix/final-gpu-readiness` branch. The server notebook checks that HEAD contains `7a7b9cc85f72574b02147f736ab6c449e677e9e1` and that `tagged_receive_vector` and `evidence_problem` import. Do not install `requirements-cpu-dev.txt` on this machine.

## 1. Checkout and the existing CUDA PyTorch

Use the Python that already imports a CUDA build of PyTorch. That is the NVIDIA container interpreter, or a virtualenv created with `--system-site-packages` so it inherits that build. A new empty virtualenv does not contain it.

```bash
git clone https://github.com/nazndev/long-context-attention-benchmark.git
cd long-context-attention-benchmark
git fetch origin
git checkout fix/final-gpu-readiness
python3 -c 'import torch, sys; print(sys.executable); print(torch.__version__, torch.version.cuda); sys.exit(0 if torch.cuda.is_available() else 2)'
```

If that command exits 2, stop. Do not pip-install a CPU wheel over it.

```bash
# Optional only when the container Python should stay untouched:
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
bash scripts/prepare_server_env.sh
```

`prepare_server_env.sh` checks CUDA PyTorch in a fresh subprocess, installs this repo with `--no-deps`, then checks the same subprocess identity again. It exits 2 if the identity changes or CUDA is missing. It does not install `requirements-cpu-dev.txt`.

`ring-flash-attn==0.1.8` and `yunchang==0.6.4` are candidate pins. DeepSpeed is an unpinned candidate. None of those combinations has been validated on this project's GPU server yet.

## 2. Hardware

```bash
mkdir -p results/processed results/raw results/correctness results/figures
bash scripts/preflight.sh | tee results/processed/preflight_server.txt
python -c "import torch; print(torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
```

Record `nvidia-smi topo -m`. Do not write PCIe unless that output shows PCIe, and do not write NVLink unless it shows NVLink.

FlashAttention work stops here when every GPU is below compute capability 8.0. `configs/benchmark.yaml` uses bf16. A GPU without bf16 support needs a separate fp16 config, not a relabeled bf16 row.

## 3. Packages

These installs are candidates. Record the fresh-subprocess torch identity before and after. A failed import stays `NOT_VALIDATED` in `python -m spbench.server_env` (the `server_stack_report` output).

```bash
python -c 'import torch; print(torch.__version__, torch.version.cuda)'
python -m pip install ring-flash-attn==0.1.8
python -m pip install deepspeed
python -m pip install yunchang==0.6.4
python -c 'import torch; print(torch.__version__, torch.version.cuda)'
python -c "import ring_flash_attn, deepspeed, yunchang, triton"
```

If `ring_flash_attn` fails because `_flash_attn_forward` or `_flash_attn_backward` does not match, keep the traceback. Do not install an unrelated attention package and call it Ring. Triton is the build that comes with the server PyTorch, not a pin chosen on the Mac.

LightSeq is not in those commands. It has no license file. Install it only after the instructor's written approval, in its own directory, with `SPBENCH_DISTFLASHATTN_LICENSE_APPROVED=1` and `SPBENCH_DISTFLASHATTN_LICENSE_APPROVAL_REFERENCE` set to that approval.

## 4. NCCL

```bash
mkdir -p results/correctness
python -m torch.distributed.run --standalone --nproc-per-node=2 -m spbench.nccl_smoke \
  --report-dir results/correctness/nccl-smoke
```

The process group timeout is 120 seconds. Each rank prints a `COLLECTIVE_REPORT` JSON object. `results/correctness/nccl-smoke/nccl-overall.json` must say `"status": "PASS"` and `"nccl_validated": true`. A Gloo run of `spbench.collective_check --backend gloo` checks the same payload and always records `"nccl_validated": false`. It is not this step.

## 5. Correctness, then one length-128 pilot

`notebooks/05_server_gpu_steps.ipynb` is the same order. A failed command sets the notebook's `failed` flag and later commands in that cell do not run. Pick a new directory per attempt.

```bash
RUN=results/raw/server/pilot-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$RUN" results/correctness
python -m torch.distributed.run --standalone --nproc-per-node=2 -m spbench.cuda_correctness \
  --method ring --variant basic --seq-len 128 \
  --report results/correctness/ring_basic_seq128.json
python -m torch.distributed.run --standalone --nproc-per-node=2 -m spbench.benchmark \
  --method ring --variant basic --seq-len 128 --phase forward \
  --correctness-dir results/correctness \
  --output "$RUN/ring_forward_seq128.jsonl"
```

The benchmark returns 2 when no matching successful correctness report exists. `--diagnostic` is a smoke timing. Those rows use `origin=diagnostic` and the measured-figure writer rejects them.

Repeat the correctness command with `--method ulysses` before any Ulysses timing. DistFlashAttn at two GPUs starts at length 256, and only after the license variables are set. Do not start length 1024 until length 128 returned 0. Use a new output path.

## 6. Four GPUs, USP

Run correctness first. `basic` with `ring_low` is rejected. A different placement or attention backend is a different result row.

```bash
python -m torch.distributed.run --standalone --nproc-per-node=4 -m spbench.cuda_correctness \
  --method usp --variant zigzag --ulysses-degree 2 --ring-degree 2 --placement ulysses_low \
  --seq-len 128 --report results/correctness/usp_zigzag_ulysses_low_seq128.json
python -m torch.distributed.run --standalone --nproc-per-node=4 -m spbench.benchmark \
  --method usp --variant zigzag --ulysses-degree 2 --ring-degree 2 --placement ulysses_low \
  --seq-len 128 --phase forward_backward \
  --correctness-dir results/correctness \
  --output results/raw/server/usp-$(date -u +%Y%m%dT%H%M%SZ)/usp_forward_backward_seq128.jsonl
```

## 7. Two servers

On each server, after the interface and link speed are known:

```bash
export NCCL_SOCKET_IFNAME=<checked_interface>
export SPBENCH_NODES=2
python -m torch.distributed.run --nnodes=2 --nproc-per-node=2 \
  --node-rank=<0_or_1> --master-addr=<node0> --master-port=<port> \
  -m spbench.benchmark --method ring --variant basic --seq-len 128 --phase forward \
  --correctness-dir results/correctness \
  --output results/raw/server/ring_two_node_forward_seq128.jsonl
```

A configured interface name is not proof of 100 Gb Ethernet. Record the negotiated speed.

## 8. Profiling

Only after a timing command has returned 0. The iteration body is wrapped in an NVTX range named `spbench_iteration`.

```bash
nsys profile --trace=cuda,nvtx,nccl --cuda-trace-scope=process-tree \
  --output=traces/host_ring_seq128 \
  python -m torch.distributed.run --standalone --nproc-per-node=2 -m spbench.benchmark \
  --method ring --variant basic --seq-len 128 --phase forward \
  --correctness-dir results/correctness
```

The Mac can classify a synthetic interval document. It cannot classify a real Nsight trace. Overlap stays null in throughput rows until a captured trace is exported and classified. A profile summary sets `eligible_for_throughput_plot` false. Do not copy those numbers into the throughput table.

## 9. Export

Copy `results/raw/server/`, `results/correctness/`, and `results/processed/preflight_server.txt` off the machine. On the Mac, `python -m spbench.readiness --run-pytest` writes `reports/generated/readiness.json`. Exit 0 means the software gates passed. GPU, transport, and real-trace gates stay BLOCKED or NOT_RUN.

## Troubleshooting

| Symptom | Meaning |
| --- | --- |
| `nvidia-smi` missing | This is not the GPU server. |
| compute capability 7.5 | T4. FlashAttention kernels are not available. |
| `ring_flash_attn` import error | FlashAttention private API mismatch. Keep the traceback. |
| NCCL timeout | Ranks did not meet. Check `RANK`, `MASTER_ADDR`, and that an old process is not still holding the GPUs. |
| return code 2 and a JSONL row with `status=blocked` | The case was rejected or a package was missing. It is not a timing. |
| CUDA OOM | Capacity evidence for that length. Do not continue that phase. |
| `LOCAL_WORLD_SIZE` greater than visible GPUs | The launch would put two ranks on one GPU. Stop. |
