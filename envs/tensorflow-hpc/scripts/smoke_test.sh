#!/usr/bin/env bash
# smoke_test.sh — validação funcional em poucos segundos.
#
# Verifica o encadeamento completo: import → dados → treino → salvamento →
# avaliação → inferência. Serve para descobrir instalação quebrada antes de
# gastar fila com treinos completos.
#
# IMPORTANTE: os tempos deste teste NÃO são evidência de desempenho — o
# conjunto é reduzido e a execução pode ocorrer no nó de login.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

OUT_DIR="${OUT_DIR:-results/smoke}"
mkdir -p "$OUT_DIR" logs

# shellcheck source=/dev/null
source scripts/env-common.sh

echo "== 1/6 ambiente =="
python scripts/check_tensorflow.py --device cpu --json-out "$OUT_DIR/check_tensorflow.json"

echo "== 2/6 dados =="
if [[ ! -f data/mnist.npz ]]; then
  python scripts/prepare_data.py --data-dir data
else
  echo "[smoke] data/mnist.npz presente"
fi

echo "== 3/6 treino reduzido (1 época, 2000 amostras) =="
python src/train.py \
  --device cpu \
  --config configs/mnist.yaml \
  --out-dir "$OUT_DIR" \
  --run-name smoke \
  --epochs 1 \
  --limit-train 2000 \
  --limit-val 500 \
  --warmup-batches 2

echo "== 4/6 avaliação (500 amostras de teste) =="
python src/evaluate.py \
  --out-dir "$OUT_DIR" \
  --limit-test 500 \
  --max-examples 4

echo "== 5/6 inferência =="
python src/predict.py --out-dir "$OUT_DIR" --index 0 --top-k 3

echo "== 6/6 relatório comparativo (uma execução) =="
python scripts/compare_results.py --results-dir "$OUT_DIR/.." --include "$(basename "$OUT_DIR")" --out "$OUT_DIR/COMPARISON.md"

echo
echo "SMOKE TEST: OK — artefatos em $OUT_DIR"
