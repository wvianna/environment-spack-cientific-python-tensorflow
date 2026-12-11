#!/usr/bin/env bash
# run_gpu.sh — treino completo pedindo GPU, a partir do nó atual.
#
# Use dentro de uma alocação com `--gres=gpu:1`. A detecção é validada antes do
# treino; se o TensorFlow não enxergar a GPU, o script falha em vez de treinar
# silenciosamente em CPU.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

RUN_NAME="${RUN_NAME:-gpu-$(hostname -s)-$(date +%Y%m%d-%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/$RUN_NAME}"
CONFIG="${CONFIG:-configs/mnist.yaml}"

# shellcheck source=/dev/null
source scripts/env-common.sh

mkdir -p logs "$OUT_DIR"

echo "[run_gpu] run=$RUN_NAME out=$OUT_DIR"
python scripts/check_gpu.py --json-out "$OUT_DIR/check_gpu.json"

python src/train.py \
  --device gpu \
  --config "$CONFIG" \
  --out-dir "$OUT_DIR" \
  --run-name "$RUN_NAME"
