#!/usr/bin/env bash
# run_cpu.sh — treino completo em CPU, a partir do nó atual.
#
# Use dentro de uma alocação (salloc) ou em job. Não rode medições de
# desempenho no nó de login.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

RUN_NAME="${RUN_NAME:-cpu-$(hostname -s)-$(date +%Y%m%d-%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/$RUN_NAME}"
CONFIG="${CONFIG:-configs/mnist.yaml}"

# shellcheck source=/dev/null
source scripts/env-common.sh

mkdir -p logs "$OUT_DIR"

echo "[run_cpu] run=$RUN_NAME out=$OUT_DIR"
python scripts/check_tensorflow.py --device cpu --json-out "$OUT_DIR/check_tensorflow.json"

python src/train.py \
  --device cpu \
  --config "$CONFIG" \
  --out-dir "$OUT_DIR" \
  --run-name "$RUN_NAME"
