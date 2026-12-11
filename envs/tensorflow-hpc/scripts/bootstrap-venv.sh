#!/usr/bin/env bash
# bootstrap-venv.sh — recria a camada Python (venv) sobre a view do Spack.
#
# Uso:
#   bash scripts/bootstrap-venv.sh [--force]
#
# Etapas:
#   1. exige a view do ambiente Spack já instalada (não executa spack install);
#   2. cria a venv com o Python da view;
#   3. liga a venv à view via .pth (NumPy, Pandas, SciPy, Matplotlib, sklearn...);
#   4. instala o TensorFlow e dependências pinadas em requirements.lock.txt.
#
# Não grava nada fora de envs/tensorflow-hpc/.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VIEW="$PROJECT_ROOT/.spack-env/view"
VENV="$PROJECT_ROOT/venv"
REQUIREMENTS="$PROJECT_ROOT/requirements.lock.txt"
FORCE=0

# Somente o nó de gerenciamento tem Internet: criar a venv exige pip.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "erro: bootstrap-venv.sh instala pacotes e exige Internet." >&2
  echo "       Rode no nó de login (mgt1), fora de qualquer alocação Slurm." >&2
  exit 3
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --force) FORCE=1; shift ;;
    -h|--help) sed -n '2,10p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "erro: argumento desconhecido: $1" >&2; exit 2 ;;
  esac
done

if [[ ! -x "$VIEW/bin/python3" ]]; then
  cat >&2 <<EOF
erro: view do Spack ausente em $VIEW

O ambiente Spack precisa estar instalado antes da venv:
  spack -e "$PROJECT_ROOT" concretize
  spack -e "$PROJECT_ROOT" install
EOF
  exit 1
fi

if [[ -d "$VENV" && $FORCE -eq 0 ]]; then
  echo "[venv] já existe em $VENV (use --force para recriar)"
  exit 0
fi

if [[ $FORCE -eq 1 && -d "$VENV" ]]; then
  echo "[venv] removendo $VENV"
  rm -rf "$VENV"
fi

echo "[venv] criando com $("$VIEW/bin/python3" -V 2>&1)"
"$VIEW/bin/python3" -m venv --system-site-packages "$VENV"

# Liga a venv aos pacotes científicos da view. Sem isso, o pip tentaria
# recompilar NumPy/SciPy a partir do código-fonte.
echo "$VIEW/lib/python3.11/site-packages" > "$VENV/lib/python3.11/site-packages/spack-view.pth"

echo "[venv] instalando dependências pinadas"
"$VENV/bin/python" -m pip install --disable-pip-version-check --no-input \
  -r "$REQUIREMENTS"

echo "[venv] pronta:"
"$VENV/bin/python" -c "import sys, numpy, pandas, sklearn, matplotlib; print('python', sys.version.split()[0], '| numpy', numpy.__version__, '| pandas', pandas.__version__, '| sklearn', sklearn.__version__, '| matplotlib', matplotlib.__version__)"
