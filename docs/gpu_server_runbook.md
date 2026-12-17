# GPU server runbook

Use commit `20f8b9e` or a descendant that contains `spbench.nccl_smoke`. Do not install `requirements-cpu-dev.txt` on this machine.

## 1. Checkout

```bash
git clone https://github.com/nazndev/long-context-attention-benchmark.git
cd long-context-attention-benchmark
git fetch origin
git checkout fix/final-gpu-readiness
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e . --no-deps
python -m pip install PyYAML pandas matplotlib pytest
python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

If that print shows a CPU wheel, stop. The server image must already contain a CUDA build of PyTorch. This installer does not replace it.

## 2. Hardware

```bash
bash scripts/preflight.sh | tee results/processed/preflight_server.txt
python -c "import torch; print(torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
```

Record `nvidia-smi topo -m`. Do not write PCIe unless that output shows PCIe, and do not write NVLink unless it shows NVLink.

FlashAttention work stops here when every GPU is below compute capability 8.0. `configs/benchmark.yaml` uses bf16. A GPU without bf16 support needs a separate fp16 config, not a relabeled bf16 row.

## 3. Packages

```bash
python -m pip install ring-flash-attn==0.1.8
python -m pip install deepspeed
python -m pip install yunchang==0.6.4
python -c "import ring_flash_attn, deepspeed, yunchang"
```

If `ring_flash_attn` fails because `_flash_attn_forward` does not match, keep the traceback. Do not install an unrelated attention package and call it Ring.

LightSeq is not in those commands. It has no license file. Install it only after the instructor's written approval, in its own directory, with `SPBENCH_DISTFLASHATTN_LICENSE_APPROVED=1` and `SPBENCH_DISTFLASHATTN_LICENSE_APPROVAL_REFERENCE` set to that approval.

## 4. NCCL

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 -m spbench.nccl_smoke
```

Each rank must print `status=PASS`. A BLOCKED line means CUDA or NCCL is missing. This is not a throughput result.

The Gloo check remains:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 -m spbench.distributed_smoke
```

## 5. Length 128, then 1024

`notebooks/05_server_gpu_steps.ipynb` runs these in order. From the shell:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 -m spbench.benchmark \
  --method ring --variant basic --seq-len 128 --phase forward_backward \
  --output results/raw/server/ring_forward_backward_seq128.jsonl
python -m torch.distributed.run --standalone --nproc-per-node=2 -m spbench.benchmark \
  --method ulysses --seq-len 128 --phase forward_backward \
  --output results/raw/server/ulysses_forward_backward_seq128.jsonl
```

Length 1024 uses the same commands with `--seq-len 1024` and a new output path. Do not reuse an output path from an older run.

DistFlashAttn at two GPUs starts at length 256 because the local length must be a multiple of 128.

## 6. Four GPUs, USP

```bash
python -m torch.distributed.run --standalone --nproc-per-node=4 -m spbench.benchmark \
  --method usp --variant zigzag --ulysses-degree 2 --ring-degree 2 --placement ulysses_low \
  --seq-len 128 --phase forward_backward \
  --output results/raw/server/usp_forward_backward_seq128.jsonl
```

`basic` with `ring_low` is rejected.

## 7. Two servers

On each server, after the interface and link speed are known:

```bash
export NCCL_SOCKET_IFNAME=<checked_interface>
export SPBENCH_NODES=2
python -m torch.distributed.run --nnodes=2 --nproc-per-node=2 \
  --node-rank=<0_or_1> --master-addr=<node0> --master-port=<port> \
  -m spbench.benchmark --method ring --variant basic --seq-len 128 --phase forward \
  --output results/raw/server/ring_two_node_forward_seq128.jsonl
```

A configured interface name is not proof of 100 Gb Ethernet. Record the negotiated speed.

## 8. Profiling

Only after a timing command has returned 0:

```bash
nsys profile --trace=cuda,nvtx,nccl --cuda-trace-scope=process-tree \
  --output=traces/host_ring_seq128 \
  python -m torch.distributed.run --standalone --nproc-per-node=2 -m spbench.benchmark \
  --method ring --variant basic --seq-len 128 --phase forward
```

Overlap stays null until a trace is classified. Do not mix profiled runs into the throughput table.

## 9. Export

Copy `results/raw/server/` and `results/processed/preflight_server.txt` off the machine. `python -m spbench.readiness --pytest-passed` on the Mac writes `reports/generated/readiness.json` for the CPU gates only.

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
