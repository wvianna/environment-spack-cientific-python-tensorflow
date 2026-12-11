#!/usr/bin/env bash
#SBATCH --job-name=tf-mnist-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#
# Experimentos B e C — executados no nó GPU (`pedro-alvares-cabral`).
#
#   C) GPU:   sbatch slurm/mnist_gpu.slurm
#   B) CPU:   sbatch --export=ALL,TF_DEVICE=cpu --job-name=tf-mnist-gpunode-cpu \
#                   slurm/mnist_gpu.slurm
#
# O experimento B roda no MESMO nó físico, com CUDA escondido. É o par correto
# para atribuir a diferença de tempo ao dispositivo, e não ao hardware do nó.
#
# A validação `check_gpu.py` confirma alocação de memória e utilização real da
# GPU antes do treino; sem ela, "tinha GPU no nó" não é evidência de uso.

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -f "$PROJECT_ROOT/spack.yaml" ]]; then
  echo "erro: submeta a partir de envs/tensorflow-hpc (spack.yaml não encontrado em $PROJECT_ROOT)" >&2
  exit 3
fi
cd "$PROJECT_ROOT"

# TF_DEVICE permite reaproveitar este script para o experimento B.
TF_DEVICE="${TF_DEVICE:-gpu}"
if [[ "$TF_DEVICE" != "cpu" && "$TF_DEVICE" != "gpu" ]]; then
  echo "erro: TF_DEVICE deve ser cpu ou gpu (recebido: $TF_DEVICE)" >&2
  exit 2
fi

case "$TF_DEVICE" in
  gpu) SCENARIO=C ;;
  cpu) SCENARIO=B ;;
esac
RUN_NAME="${RUN_NAME:-${SCENARIO,,}-job${SLURM_JOB_ID}}"
OUT_DIR="results/$RUN_NAME"
mkdir -p logs "$OUT_DIR"

# shellcheck source=/dev/null
source scripts/env-common.sh

{
  echo "date=$(date -Is)"
  echo "scenario=$SCENARIO tf_device=$TF_DEVICE"
  echo "job_id=$SLURM_JOB_ID job_name=$SLURM_JOB_NAME"
  echo "partition=$SLURM_JOB_PARTITION node=${SLURMD_NODENAME:-$(hostname -s)}"
  echo "nodelist=$SLURM_JOB_NODELIST cpus=$SLURM_CPUS_PER_TASK"
  echo "gres=${SLURM_JOB_GRES:-nenhum}"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-<herdado>}"
  echo "omp_num_threads=$OMP_NUM_THREADS"
  echo "threads_repeats=$(grep -E '^(repeats|threads):' configs/mnist.yaml | tr '\n' ' ')"
  echo "nvidia_smi=$(nvidia-smi -L 2>&1 | head -n 2 | tr '\n' ' ')"
} | tee "$OUT_DIR/slurm-context.txt"

if [[ "$TF_DEVICE" == "gpu" ]]; then
  echo "== validação de uso efetivo da GPU =="
  python scripts/check_gpu.py --json-out "$OUT_DIR/check_gpu.json"
else
  echo "== validação: CUDA deve estar invisível =="
  python scripts/check_tensorflow.py --device cpu --json-out "$OUT_DIR/check_tensorflow.json"
fi

if [[ ! -f data/mnist.npz ]]; then
  echo "erro: data/mnist.npz ausente no nó de cálculo." >&2
  echo "prepare os dados no nó de login: python scripts/prepare_data.py" >&2
  exit 4
fi

echo "== treino (device=$TF_DEVICE, 3 repetições, threads=$SLURM_CPUS_PER_TASK) =="
python src/train.py \
  --device "$TF_DEVICE" \
  --config configs/mnist.yaml \
  --out-dir "$OUT_DIR" \
  --run-name "$RUN_NAME" \
  --threads "$SLURM_CPUS_PER_TASK"

echo "== avaliação =="
python src/evaluate.py --out-dir "$OUT_DIR"

echo "== inferência =="
python src/predict.py --out-dir "$OUT_DIR" --index 0 --top-k 3

echo "== comparação (incremental) =="
python scripts/compare_results.py --results-dir results || true

echo "CONCLUÍDO: $RUN_NAME ($SCENARIO, device=$TF_DEVICE)"
