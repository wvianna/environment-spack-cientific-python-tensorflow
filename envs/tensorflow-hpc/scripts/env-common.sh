# shellcheck shell=bash
# env-common.sh — carrega o ambiente TensorFlow deste projeto.
#
# Uso:
#   source scripts/env-common.sh
#
# O que faz, em ordem:
#   1. ativa o ambiente Spack (quando `spack` está disponível), para expor a
#      base científica e as toolchains;
#   2. coloca a venv com TensorFlow à frente no PATH (a view do Spack também
#      tem `python3`, e ele NÃO enxerga o TensorFlow);
#   3. exporta LD_LIBRARY_PATH com as bibliotecas CUDA dos wheels NVIDIA;
#   4. fixa variáveis de thread para que os tempos sejam comparáveis.
#
# Não executa `spack concretize`, `spack install` nem `spack spec`.

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "erro: este arquivo deve ser carregado com 'source', não executado" >&2
  exit 2
fi

TF_HPC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TF_HPC_ROOT

# --------------------------------------------------------------------------- #
# 1. Spack (opcional, apenas para expor a árvore e a view)
# --------------------------------------------------------------------------- #
if [[ "${TF_HPC_SKIP_SPACK:-0}" != "1" ]] && command -v spack >/dev/null 2>&1; then
  if [[ -z "${SPACK_ENV:-}" ]] && [[ -f "$TF_HPC_ROOT/spack.yaml" ]]; then
    # Ativação é leitura: só exporta variáveis de shell.
    spack env activate -d "$TF_HPC_ROOT" >/dev/null 2>&1 || true
  fi
fi

# --------------------------------------------------------------------------- #
# 2. venv com TensorFlow sempre na frente
# --------------------------------------------------------------------------- #
export VENV_PY="$TF_HPC_ROOT/venv/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
  echo "erro: venv ausente em $TF_HPC_ROOT/venv" >&2
  echo "recrie com: bash scripts/bootstrap-venv.sh" >&2
  return 1 2>/dev/null || exit 1
fi
export PATH="$TF_HPC_ROOT/venv/bin:$PATH"
unset PYTHONPATH
export PYTHONNOUSERSITE=1

# --------------------------------------------------------------------------- #
# 3. Bibliotecas CUDA empacotadas pelo wheel (nvidia-*-cu12)
# --------------------------------------------------------------------------- #
_nvidia_site="$TF_HPC_ROOT/venv/lib/python3.11/site-packages/nvidia"
if [[ -d "$_nvidia_site" ]]; then
  _nvidia_libs=""
  while IFS= read -r _dir; do
    _nvidia_libs="${_nvidia_libs}${_dir}:"
  done < <(find "$_nvidia_site" -maxdepth 2 -type d -name lib 2>/dev/null | sort)
  if [[ -n "$_nvidia_libs" ]]; then
    export LD_LIBRARY_PATH="${_nvidia_libs}${LD_LIBRARY_PATH:-}"
  fi
  unset _nvidia_libs _dir
fi
unset _nvidia_site

# --------------------------------------------------------------------------- #
# 4. Threads e verbosidade
# --------------------------------------------------------------------------- #
# Dentro de uma alocação Slurm, o número de threads DEVE vir da alocação, não
# do shell que submeteu. `sbatch` exporta o ambiente do usuário por padrão, e um
# OMP_NUM_THREADS=64 herdado de um `source` no nó de login sobrecarregaria um job
# de 8 CPUs (oversubscription), invalidando a medição.
if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
  export OMP_NUM_THREADS="${TF_HPC_FORCE_THREADS:-$SLURM_CPUS_PER_TASK}"
else
  export OMP_NUM_THREADS="${TF_HPC_FORCE_THREADS:-${OMP_NUM_THREADS:-$(nproc)}}"
fi
export TF_NUM_INTRAOP_THREADS="${TF_HPC_FORCE_THREADS:-$OMP_NUM_THREADS}"
export TF_NUM_INTEROP_THREADS="${TF_HPC_FORCE_THREADS:-2}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
# Impede a criação de threads extras do OpenMP aninhadas.
export KMP_BLOCKTIME="${KMP_BLOCKTIME:-0}"

echo "[env] root=$TF_HPC_ROOT"
echo "[env] python=$("$VENV_PY" -V 2>&1)"
echo "[env] OMP_NUM_THREADS=$OMP_NUM_THREADS TF_INTRA=$TF_NUM_INTRAOP_THREADS"
if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
  echo "[env] alocação Slurm: job=$SLURM_JOB_ID cpus/task=$SLURM_CPUS_PER_TASK"
fi
