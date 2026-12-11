#!/usr/bin/env bash
#SBATCH --job-name=tf-gpu-check
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#
# Job de validação: prova que o TensorFlow enxerga e usa a GPU.
# Barato e rápido — use antes de submeter treinos completos.
#
#   sbatch slurm/check_gpu.slurm
#
# Saída em logs/ e results/gpu-check-<jobid>/.

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -f "$PROJECT_ROOT/spack.yaml" ]]; then
  echo "erro: submeta a partir de envs/tensorflow-hpc" >&2
  exit 3
fi
cd "$PROJECT_ROOT"

OUT_DIR="results/gpu-check-${SLURM_JOB_ID}"
mkdir -p logs "$OUT_DIR"

# shellcheck source=/dev/null
source scripts/env-common.sh

{
  echo "date=$(date -Is)"
  echo "job_id=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION"
  echo "node=${SLURMD_NODENAME:-$(hostname -s)} gres=${SLURM_JOB_GRES:-nenhum}"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-<herdado>}"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total,compute_cap \
    --format=csv
} | tee "$OUT_DIR/slurm-context.txt"

python scripts/check_gpu.py --json-out "$OUT_DIR/check_gpu.json"
