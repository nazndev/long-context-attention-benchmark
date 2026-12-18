#!/usr/bin/env bash
# Prepare the GPU server interpreter. This script does not install a CPU PyTorch.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/processed results/raw results/correctness results/figures
if [[ "${1:-}" == *requirements-cpu-dev.txt* ]]; then
  echo "Refusing to install requirements-cpu-dev.txt. That file is the Mac CPU lockfile." >&2
  exit 2
fi
PYTHON="${PYTHON:-python3}"
echo "python executable: $("$PYTHON" -c 'import sys; print(sys.executable)')"
if ! "$PYTHON" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 2)'; then
  echo "CUDA PyTorch is not available in $PYTHON." >&2
  echo "Use the NVIDIA container interpreter, or create the venv with: python3 -m venv --system-site-packages .venv" >&2
  echo "Do not install requirements-cpu-dev.txt and do not replace the CUDA wheel." >&2
  exit 2
fi
before="$("$PYTHON" -c 'import torch; print(torch.__version__); print(torch.version.cuda)')"
"$PYTHON" -m pip install -e . --no-deps
"$PYTHON" -m pip install PyYAML pandas matplotlib pytest
after="$("$PYTHON" -c 'import torch; print(torch.__version__); print(torch.version.cuda)')"
if [[ "$before" != "$after" ]]; then
  echo "PyTorch identity changed. Stop and restore the server CUDA build." >&2
  exit 2
fi
printf '%s\n' "$before" | tee results/processed/torch_identity.txt
echo "torch identity unchanged"
echo "Candidate pins, not validated by this script: ring-flash-attn==0.1.8, yunchang==0.6.4, deepspeed unpinned, Triton from the server PyTorch."
