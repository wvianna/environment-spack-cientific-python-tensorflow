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

### Aprovação A5 — Limpeza de resíduos

- **Solicitado:** remover arquivos residuais de jobs não válidos.
- **Escopo escolhido pelo usuário:** apagar **apenas os logs**, manter
  `results/` para auditoria.
- **Executado:** remoção de 4 arquivos de log dos jobs 27256/27257.
- **Decisão do usuário:** APROVADO (opção explícita na consulta).

### Aprovação A6 — Reexecução com metodologia v2

- **Solicitado:** "confira a metodologia dos testes e refaça os testes com novo
  relatório comparativo. Descarte os testes anteriores." e "repita o teste 3
  vezes para determinar o desvio padrão e elementos estatísticos."
- **Mudanças:** reescrita de `train.py` e `compare_results.py`; 8 CPUs em todos
  os cenários; 3 repetições; estatística com IC 95%.
- **Recursos:** 3 jobs de ~2 min (8 CPUs cada; 1 GPU em dois deles).
- **Decisão do usuário:** APROVADO.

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
# 31 passed
```

### 11. Primeira submissão (metodologia v1 — descartada)

```bash
sbatch slurm/check_gpu.slurm                                        # 27254
sbatch slurm/mnist_cpu.slurm                                        # 27255
sbatch slurm/mnist_gpu.slurm                                        # 27256
sbatch --export=ALL,TF_DEVICE=cpu --job-name=tf-mnist-gpunode-cpu \
       slurm/mnist_gpu.slurm                                        # 27257
```

Todos concluíram com `ExitCode 0:0`. A GPU foi confirmada (`PASS`, 96% de
utilização). **Porém a medição foi invalidada** por dois defeitos:

1. `OMP_NUM_THREADS=64` herdado do shell de submissão em jobs de 8 CPUs;
2. aquecimento com `train_on_batch` não traçava a função de validação, deixando
   a época 1 do GPU em 6,29 s contra ~1,15 s das seguintes.

Resultados e logs dessa rodada foram descartados a pedido do usuário.

---

## Rodada v2 — metodologia corrigida (vigente)

### 12. Correções aplicadas

| Arquivo | Correção |
|---|---|
| `scripts/env-common.sh` | `OMP_NUM_THREADS` derivado de `SLURM_CPUS_PER_TASK`; `TF_HPC_FORCE_THREADS` para override |
| `src/utils.py` | `resolve_threads()` com precedência explícita e origem registrada; `set_intra_op_parallelism_threads` aplicado programaticamente |
| `src/train.py` | reescrito: `--repeats` e `--threads`; aquecimento com `fit` completo + `validation_data`; medição em um único `fit(epochs=N)` com callback; agregação por mediana |
| `scripts/compare_results.py` | reescrito: estatística (mediana, s, CV, IC95 via t de Student), propagação de incerteza do speedup, par principal por mesmo nó |
| `configs/mnist.yaml` | `repeats: 3`, `threads: null` |
| `slurm/mnist_cpu.slurm` | 8 CPUs (antes 16), `--threads "$SLURM_CPUS_PER_TASK"` |
| `slurm/mnist_gpu.slurm` | `--threads "$SLURM_CPUS_PER_TASK"`; registra `omp_num_threads` e `repeats` no contexto |
| `tests/test_statistics.py` | 14 testes novos: `describe()` conferido à mão, `n=1` sem dispersão inventada, precedência de threads, propagação de incerteza, exclusão de configurações incompatíveis |

### 13. Descarte da rodada v1

```bash
scancel 27255                                  # job obsoleto
rm -rf results/b-job27257 results/c-job27256 results/comparison results/smoke
rm -f  results/COMPARISON.md
rm -rf results/cpuA-job27255
```

Preservado apenas `results/gpu-check-27254/` (evidência válida de `PASS`).

### 14. Validação antes de submeter

```bash
bash -n scripts/*.sh slurm/*.slurm               # SINTAXE OK
python -m pytest tests -q                        # 31 passed
# smoke da nova train.py:
python src/train.py --device cpu --out-dir /tmp/w --epochs 4 \
  --limit-train 6000 --limit-val 1000 --repeats 1
# épocas: 0,822 / 0,717 / 0,767 / 0,727 s → retraçado eliminado
```

### 15. Submissão v2

```bash
sbatch slurm/mnist_cpu.slurm                                              # 27272
sbatch slurm/mnist_gpu.slurm                                              # 27273
sbatch --export=ALL,TF_DEVICE=cpu --job-name=tf-mnist-gpunode-cpu \
       slurm/mnist_gpu.slurm                                              # 27274
```

### 16. Execução

| Job | Cenário | Nó | Estado | Elapsed | ExitCode |
|---|---|---|---|---|---|
| 27272 | A — CPU | `vasco-da-gama` | `COMPLETED` | 00:01:36 | 0:0 |
| 27273 | C — GPU | `pedro-alvares-cabral` | `COMPLETED` | 00:00:52 | 0:0 |
| 27274 | B — CPU no nó GPU | `pedro-alvares-cabral` | `COMPLETED` | 00:01:36 | 0:0 |

Verificações pós-execução (todas satisfeitas):

- `omp_num_threads=8` com `cpus=8` nos três `slurm-context.txt`;
- `threads_source="--threads"` e `repeats=3` nos três `metadata.json`;
- `check_gpu.json` → `PASS`, 92% de utilização (job 27273);
- A e B produziram acurácia de teste **idêntica** (0,9895) em nós diferentes.

### 17. Resultado

| Cenário | Mediana (s) | s | CV % | IC95 (s) | Acurácia teste |
|---|---|---|---|---|---|
| A | 20,758 | 0,479 | 2,31 | 19,53–21,91 | 0,9895 |
| B | 21,595 | 0,205 | 0,95 | 21,09–22,11 | 0,9895 |
| C | 5,235 | 0,019 | 0,37 | 5,18–5,28 | 0,9912 |

**Speedup B×C = 4,12× (IC95 4,08–4,17, ±1,0%)**; A×C = 3,96×.
Regime estacionário: 4,18×.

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

### SPEC_DEVIATION-005 — Metodologia v1 descartada

- **Causa:** `OMP_NUM_THREADS` herdado do shell de submissão (oversubscription) e
  aquecimento ineficaz; uma execução por cenário, sem dispersão.
- **Impacto:** primeira rodada (jobs 27254–27257) invalidada; resultados e logs
  descartados.
- **Compensação:** v2 com 3 repetições, threads derivados da alocação,
  aquecimento completo e medição por callback; `tests/test_statistics.py`
  cobre a lógica estatística.

---

## Estado final desta sessão

| Etapa | Status |
|---|---|
| Inventário | `CONCLUÍDO` |
| Ambiente Spack | `CONCLUÍDO` |
| venv + TensorFlow | `CONCLUÍDO` |
| Dataset | `CONCLUÍDO` (em `mgt1`) |
| Testes automatizados | `CONCLUÍDO` — 31 passed |
| Jobs Slurm | `CONCLUÍDO` — 27272/27273/27274, `ExitCode 0:0` |
| Uso efetivo de GPU | `CONCLUÍDO` — `PASS`, 92% de utilização |
| Comparação CPU × GPU | `CONCLUÍDO` — 4,12× (IC95 4,08–4,17) |
| Relatório estatístico | `CONCLUÍDO` — `results/COMPARISON.md` |
| Fila de jobs | vazia |
