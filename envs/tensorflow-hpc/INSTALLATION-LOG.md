# INSTALLATION-LOG — tensorflow-hpc

Registro cronológico de comandos, decisões, erros e gates.
Sessão: 2026-12-11 · Nó de trabalho: `mgt1` · Agente: GitHub Copilot

---

## Fase F0/F1 — Contexto e escopo

- Lido `HANDOFF.md` da raiz e `docs/memorial-spack-tensorflow.md`.
- Escopo declarado em [`PROJECT-STATUS.md`](PROJECT-STATUS.md) §1.
- Decisão de trabalho: planejar/concretizar em `mgt1`; executar em nós de cálculo.

## Fase F2 — Inventário somente leitura

```bash
bash .agents/skills/spack-hpc-environment/scripts/inspect-hpc.sh
bash .agents/skills/spack-hpc-environment/scripts/inspect-spack.sh
```

Resultado em [`CLUSTER-INVENTORY.md`](CLUSTER-INVENTORY.md). Nenhuma escrita.

Consultas pontuais adicionais (todas leitura):

```bash
spack info py-tensorflow
spack location -p py-tensorflow          # → /opt/software/.../packages/py-tensorflow
spack find py-tensorflow                 # → vazio
spack find -lv python@3.11.7 py-numpy@1.26.4 py-pandas@2.2.3 py-matplotlib@3.8.4 py-scikit-learn@1.5.2
df -h /home /tmp ; du -sh ~/spack
curl -sSI https://pypi.org/simple/tensorflow/         # HTTP 200 em mgt1
sinfo -N ; scontrol show node pedro-alvares-cabral ; squeue
ls -d /usr/local/cuda*                   # /usr/local/cuda → cuda-12.9
```

## Fase F3 — Descoberta de pacotes

| Pacote | Versão | Variante | Disponibilidade | Ação | Confiança |
|---|---|---|---|---|---|
| `py-tensorflow` | 2.18.0 (preferida) | `+cuda` default, exige `bazel@6.5.0` | não instalado | não usar (ADR-001) | CONFIRMADO |
| `python` | 3.11.7 | `+shared` | instalado | reutilizar | CONFIRMADO |
| `py-numpy` | 1.26.4 | default | instalado (2 builds) | reutilizar | CONFIRMADO |
| `py-pandas` | 2.2.3 | `~excel~performance` | instalado | reutilizar | CONFIRMADO |
| `py-matplotlib` | 3.8.4 | `backend=agg` | instalado | reutilizar | CONFIRMADO |
| `py-scikit-learn` | 1.5.2 | default | instalado | reutilizar | CONFIRMADO |
| `py-pyyaml` | 6.0 | default | instalado | reutilizar | CONFIRMADO |
| `cuda` | 11.8.0 | — | instalado na árvore | não usado (wheel traz 12.5) | CONFIRMADO |

Compatibilidade TF 2.18 × Python: `depends_on("python@3.9:3.12", when="@2.16:")`
— lido no `package.py`. Python 3.11.7 satisfaz.

---

## Gates de aprovação

### Aprovação A1 — Planejamento

- **Solicitado:** iniciar preparação do ambiente e do estudo de caso.
- **Base:** inventário acima + `docs/SPACK-ENVIRONMENT.md`.
- **Escopo:** criar arquivos em `envs/tensorflow-hpc/`; nenhuma alteração
  institucional.
- **Decisão do usuário:** APROVADO (solicitação direta: "crie o ambiente e faça
  os testes conforme memorial... adeque README, gitignore e handoff").

### Aprovação A2 — Preparação e concretização

- **Solicitado:** gravar `spack.yaml` e rodar `spack concretize`.
- **Specs:** 6 raízes listadas em `spack.yaml`.
- **Resultado esperado:** todas as raízes já instaladas; `install` no-op.
- **Decisão do usuário:** APROVADO (mesma solicitação).

### Aprovação A3 — Instalação

- **Solicitado:** `spack install --only-concrete`.
- **Verificação prévia:** `spack -e "$ENV" find` já mostrava `[+]` em todas as
  specs → nada a compilar.
- **Executado:** `spack -e "$ENV" install --only-concrete`.
- **Resultado:** apenas atualização da view; 0 pacotes compilados.
- **Decisão do usuário:** coberta pela solicitação de criação do ambiente.

### Aprovação A4 — Validação operacional

- **Solicitado:** submeter `slurm/check_gpu.slurm`, `mnist_cpu.slurm`,
  `mnist_gpu.slurm` (×2, B e C).
- **Recursos:** 16 CPUs/32 GB cpu; 8 CPUs/32 GB + gpu:1 (×2); 4 CPUs/16 GB + gpu:1.
- **Validação prévia:** `sbatch --test-only` ok nos três scripts.
- **Decisão do usuário:** APROVADO ("crie o ambiente e faça os testes"; depois
  "deixe os jobs na fila para posteriormente retornarmos").

---

## Comandos de construção

### 1. Concretização

```bash
ENV=/home/william.vianna/spack/env-skill/envs/tensorflow-hpc
spack -e "$ENV" concretize
```

**Tentativa inicial falhou:**

```text
==> Error: no environment in envs/tensorflow-hpc
```

Causa: CWD em `/opt/software/spack/var/spack/repos/builtin/packages/py-tensorflow`
(herdado de um `cd` anterior). Solução: caminho absoluto. Registrado em
`docs/TROUBLESHOOTING.md` §1.

Resultado: `spack.lock` de 140 KB, todas as specs `[+]`.

### 2. Adição de PyYAML

Para ler `configs/mnist.yaml` sem depender de `pyyaml` do pip, `py-pyyaml@6.0`
foi adicionado às specs, seguido de reconcretização + `install` (no-op).

### 3. View

```bash
spack -e "$ENV" install --only-concrete
```

View em `$ENV/.spack-env/view`: `bin/`, `lib/python3.11/site-packages/` com
`numpy`, `pandas`, `sklearn`, `matplotlib`, `yaml`.

### 4. venv

```bash
"$VIEW/bin/python3" -m venv --system-site-packages "$ENV/venv"
echo "$VIEW/lib/python3.11/site-packages" \
  > "$ENV/venv/lib/python3.11/site-packages/spack-view.pth"
"$ENV/venv/bin/python" -c "import numpy, pandas, sklearn, matplotlib"
# → python 3.11.7 | numpy 1.26.4 | pandas 2.2.3 | sklearn 1.5.2 | matplotlib 3.8.4
```

### 5. TensorFlow

```bash
"$ENV/venv/bin/python" -m pip install "tensorflow[and-cuda]==2.18.0"
```

Instalados 45 pacotes, incluindo `keras-3.16.0`, `nvidia-cublas-cu12-12.5.3.2`,
`nvidia-cudnn-cu12-9.3.0.75`, `nvidia-nccl-cu12-2.21.5`,
`nvidia-cuda-runtime-cu12-12.5.82`.

### 6. Erro de Keras/NumPy e correção

Primeiro smoke test falhou em `model.save()`:

```text
ValueError: NoneType copy mode not allowed
  keras/src/backend/common/variables.py:460
```

Causa: Keras 3.16 exige NumPy ≥ 2 para `np.array(copy=None)`.
Correção: `pip install "keras==3.6.0"`. Reexecução passou.
`requirements.lock.txt` regravado.

### 7. Dataset

```bash
python scripts/prepare_data.py --data-dir data
```

Primeira execução abortou por checksum: o hash esperado no script estava
incorreto. O hash real do arquivo oficial é
`731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1`.
Script corrigido; preparação concluída com
`train=50000 val=10000 test=10000`.

### 8. Guarda de rede

Após confirmação de que **apenas `mgt1` tem Internet**, adicionado:

- `prepare_data.py`: aborta dentro de alocação Slurm (`SLURM_JOB_ID`) com
  mensagem explicando; exceção via `--allow-compute-node-download`;
- `bootstrap-venv.sh`: aborta com `exit 3` em job;
- `src/data.py`: mensagem de erro aponta a preparação em `mgt1`;
- jobs Slurm: verificam `data/mnist.npz` e saem com código 4 sem tentar download.

### 9. Smoke test

```bash
OMP_NUM_THREADS=8 bash scripts/smoke_test.sh
```

Resultado: ambiente OK → dados OK → treino 1 época → avaliação (acurácia de
teste 0,7520) → inferência (real 7, predito 7) → comparação gerada.
Registrado em `docs/RESULTS.md` §1.1.

### 10. Testes

```bash
python -m pytest tests -q
# 17 passed in 6.41s
```

### 11. Submissão

```bash
sbatch --test-only slurm/mnist_cpu.slurm    # OK, bartolomeu-dias, 16 procs
sbatch --test-only slurm/mnist_gpu.slurm    # OK, pedro-alvares-cabral, 8 procs
sbatch --test-only slurm/check_gpu.slurm    # OK, pedro-alvares-cabral, 4 procs

sbatch slurm/check_gpu.slurm                                        # 27254
sbatch slurm/mnist_cpu.slurm                                        # 27255
sbatch slurm/mnist_gpu.slurm                                        # 27256
sbatch --export=ALL,TF_DEVICE=cpu --job-name=tf-mnist-gpunode-cpu \
       slurm/mnist_gpu.slurm                                        # 27257
```

Todos `PENDING` (Resources/Priority) no momento do encerramento desta sessão —
**por decisão do usuário**, para retomada posterior.

---

## Desvios

### SPEC_DEVIATION-001 — TensorFlow fora do Spack

- **Causa:** inviabilidade de compilar `py-tensorflow` (Bazel 6.5 + horas de
  build no nó de login com gcc 8.5.0).
- **Impacto:** TensorFlow não aparece em `spack.lock`.
- **Compensação:** `requirements.lock.txt` com 45 versões exatas; ADR-001.

### SPEC_DEVIATION-002 — PyYAML adicionado ao manifesto

- **Causa:** leitura de configuração YAML sem trazer dependência do pip.
- **Impacto:** +1 raiz, já instalada; sem compilação.

### SPEC_DEVIATION-003 — Keras fixado em 3.6.0

- **Causa:** incompatibilidade Keras 3.16 × NumPy 1.26.4 da view.
- **Impacto:** versão de Keras diferente do padrão do TF 2.18.
- **Compensação:** teste automatizado de persistência cobre o caminho afetado.

### SPEC_DEVIATION-004 — Guarda anti-download em nó de cálculo

- **Causa:** restrição de rede informada pelo usuário após a construção inicial.
- **Impacto:** `prepare_data.py` e `bootstrap-venv.sh` passaram a recusar
  execução em job.
- **Compensação:** mensagens explícitas + documentação em `data/README.md`.

---

## Estado final desta sessão

| Etapa | Status |
|---|---|
| Inventário | `CONCLUÍDO` |
| Ambiente Spack | `CONCLUÍDO` |
| venv + TensorFlow | `CONCLUÍDO` |
| Dataset | `CONCLUÍDO` (em `mgt1`) |
| Smoke test CPU | `CONCLUÍDO` |
| Testes (17) | `CONCLUÍDO` |
| Jobs Slurm | `PLANEJADO` — 4 jobs na fila |
| Uso efetivo de GPU | `PENDENTE` |
| Comparação CPU × GPU | `PENDENTE` |
