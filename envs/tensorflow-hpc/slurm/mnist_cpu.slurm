#!/usr/bin/env bash
#SBATCH --job-name=tf-mnist-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#
# Experimento A — treino em CPU na partição `cpu`.
#
# 8 CPUs por tarefa, igual aos cenários B e C, para que A × B isole apenas a
# diferença entre nós (e B × C isole apenas o dispositivo). Com números
# diferentes de threads, os tempos não seriam comparáveis.
#
# Submissão (a partir de envs/tensorflow-hpc):
#   mkdir -p logs
#   sbatch slurm/mnist_cpu.slurm
#
# Os tempos obtidos aqui são a referência do speedup. O nó é escolhido pelo
# Slurm entre bartolomeu-dias e vasco-da-gama; o nome efetivo é registrado em
# results/<run>/metadata.json.

set -euo pipefail

# O Slurm copia o script para o spool, então BASH_SOURCE não aponta para o
# repositório: a raiz vem de SLURM_SUBMIT_DIR e é validada.
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -f "$PROJECT_ROOT/spack.yaml" ]]; then
  echo "erro: submeta a partir de envs/tensorflow-hpc (spack.yaml não encontrado em $PROJECT_ROOT)" >&2
  exit 3
fi
cd "$PROJECT_ROOT"

RUN_NAME="${RUN_NAME:-cpuA-job${SLURM_JOB_ID}}"
OUT_DIR="results/$RUN_NAME"
mkdir -p logs "$OUT_DIR"

# shellcheck source=/dev/null
source scripts/env-common.sh

# Registro do contexto de execução: sem isso o tempo medido não é comparável.
{
  echo "date=$(date -Is)"
  echo "job_id=$SLURM_JOB_ID job_name=$SLURM_JOB_NAME"
  echo "partition=$SLURM_JOB_PARTITION node=${SLURMD_NODENAME:-$(hostname -s)}"
  echo "nodelist=$SLURM_JOB_NODELIST cpus=$SLURM_CPUS_PER_TASK"
  echo "gres=${SLURM_JOB_GRES:-nenhum}"
  echo "cuda_visible_devices=(vazio por construção para CPU)"
  echo "omp_num_threads=$OMP_NUM_THREADS"
  echo "threads_repeats=$(grep -E '^(repeats|threads):' configs/mnist.yaml | tr '\n' ' ')"
} | tee "$OUT_DIR/slurm-context.txt"

echo "== sanidade =="
python scripts/check_tensorflow.py --device cpu --json-out "$OUT_DIR/check_tensorflow.json"

echo "== dados =="
if [[ ! -f data/mnist.npz ]]; then
  echo "erro: data/mnist.npz ausente no nó de cálculo." >&2
  echo "prepare os dados no nó de login: python scripts/prepare_data.py" >&2
  exit 4
fi

echo "== treino (3 repetições, threads=$SLURM_CPUS_PER_TASK) =="
python src/train.py \
  --device cpu \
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

echo "CONCLUÍDO: $RUN_NAME"
