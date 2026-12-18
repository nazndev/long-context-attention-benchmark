#!/usr/bin/env bash
# One authorized GPU case: hardware record, NCCL, correctness, then one timing.
# This script does not launch the experiment matrix.
#
# Two GPUs, FP16 Ulysses, length 128 forward:
#   PRECISION=fp16 METHOD=ulysses NPROC=2 SEQ=128 PHASE=forward bash scripts/run_gpu_pilot.sh
#
# Four GPUs, bf16 USP, only after compute capability is 8.0 or newer:
#   PRECISION=bf16 METHOD=usp NPROC=4 ULYSSES_DEGREE=2 RING_DEGREE=2 \
#   VARIANT=zigzag PLACEMENT=ulysses_low SEQ=128 PHASE=forward_backward \
#   bash scripts/run_gpu_pilot.sh
#
# Two servers, one case, run the same command on each machine with its own NODE_RANK:
#   ALLOW_MULTI_NODE=1 NNODES=2 NPROC=2 NODE_RANK=0 \
#   MASTER_ADDR=<node0> MASTER_PORT=29500 NCCL_SOCKET_IFNAME=<checked_interface> \
#   PRECISION=bf16 METHOD=ring SEQ=128 PHASE=forward bash scripts/run_gpu_pilot.sh
set -euo pipefail

METHOD="${METHOD:-ulysses}"
NPROC="${NPROC:-2}"
PRECISION="${PRECISION:-bf16}"
SEQ="${SEQ:-128}"
PHASE="${PHASE:-forward}"
VARIANT="${VARIANT:-}"
PLACEMENT="${PLACEMENT:-ulysses_low}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
PYTHON="${PYTHON:-python3}"

if [[ "${1:-}" == *requirements-cpu-dev.txt* ]]; then
  echo "Refusing to install requirements-cpu-dev.txt." >&2
  exit 2
fi
if [[ "${METHOD}" != "ring" && "${METHOD}" != "ulysses" && "${METHOD}" != "distflashattn" && "${METHOD}" != "usp" ]]; then
  echo "METHOD must be ring, ulysses, distflashattn, or usp." >&2
  exit 2
fi
if [[ "${PHASE}" != "forward" && "${PHASE}" != "forward_backward" ]]; then
  echo "PHASE must be forward or forward_backward." >&2
  exit 2
fi
if [[ "${PRECISION}" != "fp16" && "${PRECISION}" != "bf16" ]]; then
  echo "PRECISION must be fp16 or bf16." >&2
  exit 2
fi
if [[ "${NPROC}" -lt 2 || "${NNODES}" -lt 1 ]]; then
  echo "NPROC must be at least 2 and NNODES at least 1." >&2
  exit 2
fi
if [[ "${NNODES}" -gt 1 ]]; then
  if [[ "${ALLOW_MULTI_NODE:-}" != "1" ]]; then
    echo "Refusing a multi-node launch. Set ALLOW_MULTI_NODE=1 only after the interface and master address are known." >&2
    exit 2
  fi
  : "${MASTER_ADDR:?set MASTER_ADDR from the server, not a guessed address}"
  : "${MASTER_PORT:?set MASTER_PORT}"
  : "${NCCL_SOCKET_IFNAME:?set NCCL_SOCKET_IFNAME to the checked interface}"
  export SPBENCH_NODES=2
fi

if ! "${PYTHON}" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() and torch.version.cuda else 2)'; then
  echo "CUDA PyTorch is not available in ${PYTHON}. Do not install requirements-cpu-dev.txt." >&2
  exit 2
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is missing. Refusing to launch." >&2
  exit 2
fi

VISIBLE="$("${PYTHON}" -c 'import torch; print(torch.cuda.device_count())')"
if [[ "${VISIBLE}" -lt "${NPROC}" ]]; then
  echo "Visible GPUs (${VISIBLE}) are fewer than NPROC (${NPROC})." >&2
  exit 2
fi
LOWEST_MAJOR="$("${PYTHON}" -c 'import torch; print(min(torch.cuda.get_device_capability(i)[0] for i in range(torch.cuda.device_count())))')"
if [[ "${PRECISION}" == "bf16" && "${LOWEST_MAJOR}" -lt 8 ]]; then
  echo "A GPU is below compute capability 8.0. Refusing bf16. Use PRECISION=fp16 for a separately labeled run." >&2
  exit 2
fi

if [[ "${PRECISION}" == "fp16" ]]; then
  CONFIG="configs/kaggle_t4_fp16.yaml"
else
  CONFIG="configs/benchmark.yaml"
fi
WORLD=$((NNODES * NPROC))
if [[ "${METHOD}" == "usp" ]]; then
  : "${ULYSSES_DEGREE:?set ULYSSES_DEGREE}"
  : "${RING_DEGREE:?set RING_DEGREE}"
  if [[ $((ULYSSES_DEGREE * RING_DEGREE)) -ne "${WORLD}" ]]; then
    echo "USP degrees ${ULYSSES_DEGREE} x ${RING_DEGREE} do not equal world size ${WORLD}." >&2
    exit 2
  fi
  VARIANT="${VARIANT:-zigzag}"
elif [[ "${METHOD}" == "ring" ]]; then
  VARIANT="${VARIANT:-basic}"
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RUN="results/pilots/${STAMP}_${METHOD}_${PRECISION}_seq${SEQ}"
mkdir -p "${RUN}/nccl" "${RUN}/correctness" "${RUN}/raw" results/processed
{
  echo "=== date ==="
  date -u
  echo "=== python ==="
  "${PYTHON}" -c 'import sys, torch; print(sys.executable); print(torch.__version__); print(torch.version.cuda); print(torch.cuda.device_count())'
  echo "=== nvidia-smi -L ==="
  nvidia-smi -L || true
  echo "=== nvidia-smi topo -m ==="
  nvidia-smi topo -m || true
} | tee "${RUN}/hardware.txt"

launch() {
  if [[ "${NNODES}" -eq 1 ]]; then
    "${PYTHON}" -m torch.distributed.run --standalone --nproc-per-node="${NPROC}" "$@"
  else
    "${PYTHON}" -m torch.distributed.run \
      --nnodes="${NNODES}" --nproc-per-node="${NPROC}" --node-rank="${NODE_RANK}" \
      --master-addr="${MASTER_ADDR}" --master-port="${MASTER_PORT}" "$@"
  fi
}

echo "NCCL smoke"
set +e
launch -m spbench.nccl_smoke --report-dir "${RUN}/nccl" | tee "${RUN}/nccl_smoke.log"
NCCL_CODE=${PIPESTATUS[0]}
set -e
if [[ "${NCCL_CODE}" -ne 0 ]]; then
  echo "NCCL smoke failed with ${NCCL_CODE}. Correctness and timing were not started." >&2
  exit "${NCCL_CODE}"
fi
if [[ -f "${RUN}/nccl/nccl-overall.json" ]]; then
  "${PYTHON}" - "${RUN}/nccl/nccl-overall.json" "${WORLD}" << 'PY'
import json
import sys
report = json.loads(open(sys.argv[1], encoding="utf-8").read())
world = int(sys.argv[2])
if report.get("backend") != "nccl" or report.get("status") != "PASS" or report.get("nccl_validated") is not True or report.get("world") != world:
    raise SystemExit(f"NCCL report is not a passing NCCL result for world {world}: {report}")
print("NCCL overall", report["status"], "world", report["world"])
PY
elif [[ "${NODE_RANK}" == "0" ]]; then
  echo "NCCL smoke returned 0 but did not write ${RUN}/nccl/nccl-overall.json." >&2
  exit 2
else
  echo "This node is not rank 0. The NCCL overall report is on node 0 at ${RUN}/nccl/nccl-overall.json."
fi

EXTRA=()
if [[ "${METHOD}" == "ring" || "${METHOD}" == "usp" ]]; then
  EXTRA+=(--variant "${VARIANT}")
fi
if [[ "${METHOD}" == "usp" ]]; then
  EXTRA+=(--ulysses-degree "${ULYSSES_DEGREE}" --ring-degree "${RING_DEGREE}" --placement "${PLACEMENT}")
fi
REPORT="${RUN}/correctness/${METHOD}_${PRECISION}_seq${SEQ}.json"
echo "Correctness before timing"
set +e
launch -m spbench.cuda_correctness --config "${CONFIG}" --method "${METHOD}" --seq-len "${SEQ}" \
  --report "${REPORT}" "${EXTRA[@]}" | tee "${RUN}/correctness.log"
CORRECT_CODE=${PIPESTATUS[0]}
set -e
if [[ "${CORRECT_CODE}" -ne 0 ]]; then
  echo "Correctness failed with ${CORRECT_CODE}. Timing was not started." >&2
  exit "${CORRECT_CODE}"
fi
if [[ ! -f "${REPORT}" ]]; then
  echo "Correctness report ${REPORT} is not on this node. Copy it from node 0 before timing. Timing was not started." >&2
  exit 2
fi

OUTPUT="${RUN}/raw/${METHOD}_${PHASE}_seq${SEQ}.jsonl"
echo "One timing case"
set +e
launch -m spbench.benchmark --config "${CONFIG}" --method "${METHOD}" --seq-len "${SEQ}" \
  --phase "${PHASE}" --correctness-dir "${RUN}/correctness" --output "${OUTPUT}" "${EXTRA[@]}" \
  | tee "${RUN}/benchmark.log"
BENCH_CODE=${PIPESTATUS[0]}
set -e
if [[ "${BENCH_CODE}" -ne 0 ]]; then
  echo "Timing failed with ${BENCH_CODE}." >&2
  exit "${BENCH_CODE}"
fi
echo "Pilot directory: ${RUN}"
echo "This was one case. The full matrix was not started."
