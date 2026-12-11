# HANDOFF — `envs/tensorflow-hpc`

> Última atualização: **2026-12-11 15:05 BRT**
> Nó de trabalho: `mgt1` · Agente: GitHub Copilot · Sessão encerrada com
> **4 jobs na fila**, por decisão do usuário ("deixe os jobs na fila para
> posteriormente retornarmos").
> Estado da fila no encerramento: `27254`, `27255`, `27256`, `27257` — todos `PENDING`
> (`Resources`/`Priority`). Nenhum job foi cancelado.

## 1. Identificação do projeto

- Nome: `tensorflow-hpc`
- Caminho: `/home/william.vianna/spack/env-skill/envs/tensorflow-hpc`
- Repositório: `skills-agents` (branch `main`, HEAD `35bf055`)
- Skill aplicada: `.agents/skills/spack-hpc-environment`
- Memorial de origem: `docs/memorial-spack-tensorflow.md`

## 2. Objetivo do usuário

Criar ambiente Spack com TensorFlow funcional em CPU e GPU no cluster
Escola de Sagres, com estudo de caso MNIST reproduzível e comparação de
desempenho CPU × GPU baseada em medições reais.

## 3. Requisitos originais

| ID | Requisito | Status |
|---|---|---|
| R-001 | Ambiente Spack isolado, reproduzível (`spack.yaml` + `spack.lock`) | `CONCLUÍDO` |
| R-002 | TensorFlow funcional | `CONCLUÍDO` (CPU) |
| R-003 | TensorFlow com suporte a GPU NVIDIA | `PENDENTE` — job na fila |
| R-004 | Estudo de caso MNIST (dados, modelo, treino) | `CONCLUÍDO` |
| R-005 | Avaliação independente (split de teste) | `CONCLUÍDO` |
| R-006 | Inferência com métricas e exemplos | `CONCLUÍDO` |
| R-007 | Três cenários A/B/C com speedup | `PENDENTE` — jobs 27254–27257 |
| R-008 | Scripts Slurm funcionais | `EXECUTADO_NÃO_VALIDADO` — `--test-only` OK, execução real pendente |
| R-009 | Documentação em português com diagramas Mermaid | `CONCLUÍDO` |
| R-010 | Relatório comparativo com gráficos | `PENDENTE` — depende de R-007 |
| R-011 | README raiz, `.gitignore` e handoff atualizados | `CONCLUÍDO` |
| R-012 | Dataset obtido apenas no nó de gerenciamento | `CONCLUÍDO` — guardas implementadas |

## 4. Infraestrutura relevante

| Item | Valor |
|---|---|
| SO | Rocky Linux 8.9, kernel 4.18.0-513.5.1.el8_9 |
| CPU | AMD EPYC 7302, 64 CPUs lógicas, AVX2 (sem AVX-512), ~251 GiB |
| Nós CPU | `bartolomeu-dias`, `vasco-da-gama` (partição `cpu`) |
| Nó GPU | `pedro-alvares-cabral` (partição `gpu`), 2 × NVIDIA A2 16 GB |
| Slurm | 23.11.8 |
| Spack | 0.23.1 em `/opt/software/spack` (somente leitura) |
| Árvore gravável | `/home/william.vianna/spack` |
| Compilador | `gcc@8.5.0` (único) |
| Internet | **somente `mgt1`**; nós de cálculo sem rota externa |

## 5. Inventário realizado

[`CLUSTER-INVENTORY.md`](CLUSTER-INVENTORY.md) — com nível de confiança por item.
Coletado com `inspect-hpc.sh` e `inspect-spack.sh`, ambos somente leitura.

## 6. Estado do Spack

- Versão: 0.23.1
- `spack_root`: `/opt/software/spack` (institucional)
- `install_tree`: `/home/william.vianna/spack` (configuração do usuário)
- Ambientes registrados antes desta sessão: nenhum
- Nenhuma escrita em `/opt/software/spack` em nenhum momento

## 7. Especificações do ambiente

`spack.yaml`:

```yaml
spack:
  specs:
  - python@3.11.7 +shared
  - py-numpy@1.26.4
  - py-pandas@2.2.3
  - py-matplotlib@3.8.4 backend=agg
  - py-scikit-learn@1.5.2
  - py-pyyaml@6.0
  view: true
  concretizer:
    unify: true
  packages:
    all:
      target: [zen]
```

## 8. Pacotes solicitados

As 6 raízes acima. Nenhum `py-tensorflow` no manifesto (ver ADR-001).

## 9. Pacotes instalados

**Nenhum pacote compilado nesta sessão.** Todas as raízes e dependências já
existiam na árvore `~/spack`; `spack install --only-concrete` apenas atualizou a
view. Constatação registrada: `spack find py-tensorflow` → vazio.

Fora do Spack (venv): `tensorflow==2.18.0`, `keras==3.6.0`, 12 pacotes
`nvidia-*-cu12` (CUDA 12.5, cuDNN 9.3), 45 pacotes no total — ver
`requirements.lock.txt`.

## 10. Pacotes externos reutilizados

Nenhum declarado no manifesto. O CUDA institucional (`/usr/local/cuda` →
`cuda-12.9`) **não** é usado: o wheel do TensorFlow traz CUDA 12.5 próprio.

## 11. Versões e dependências relevantes

| Componente | Versão | Origem |
|---|---|---|
| Python | 3.11.7 | Spack (árvore) |
| NumPy | 1.26.4 | Spack |
| Pandas | 2.2.3 | Spack |
| SciPy | 1.13.1 | Spack |
| scikit-learn | 1.5.2 | Spack |
| Matplotlib | 3.8.4 (`backend=agg`) | Spack |
| PyYAML | 6.0 | Spack |
| TensorFlow | 2.18.0 (build CUDA 12.5.1, cuDNN 9) | wheel |
| Keras | **3.6.0** (fixado) | wheel |
| CUDA empacotado | 12.5 | `nvidia-*-cu12` na venv |

## 12. Arquivos criados

```text
envs/tensorflow-hpc/
├── spack.yaml · spack.lock · requirements.lock.txt · requirements-dev.txt
├── .gitignore
├── README.md · HANDOFF.md · CLUSTER-INVENTORY.md
├── PROJECT-STATUS.md · INSTALLATION-LOG.md · VALIDATION-REPORT.md
├── configs/mnist.yaml
├── data/README.md                 (+ mnist.npz gerado, não versionado)
├── src/{utils,data,model,train,evaluate,predict}.py
├── scripts/{env-common,bootstrap-venv,run_cpu,run_gpu,smoke_test}.sh
├── scripts/{prepare_data,check_tensorflow,check_gpu,compare_results}.py
├── slurm/{mnist_cpu,mnist_gpu,check_gpu}.slurm
├── tests/{test_data,test_model,test_inference}.py
├── results/README.md
└── docs/{ARCHITECTURE,SPACK-ENVIRONMENT,TENSORFLOW-BASICS,EXPERIMENTS,RESULTS,TROUBLESHOOTING}.md
```

## 13. Arquivos modificados (fora do ambiente)

| Arquivo | Alteração |
|---|---|
| `README.md` (raiz) | título/intro ajustados; `envs/` descrito como produto da skill; seção nova de `tensorflow-hpc`; seção `sci-python` marcada como histórica; nome da skill corrigido |
| `.gitignore` (raiz) | adicionadas regras para `envs/*/venv/`, `.spack-env/`, `logs/`, `results/*/`, `data/*.npz` |
| `HANDOFF.md` (raiz) | atualizado para refletir a nova sessão |

## 14. Comandos que mudaram estado

```bash
spack -e "$ENV" concretize                                   # gerou spack.lock
spack -e "$ENV" install --only-concrete                      # atualizou a view (no-op)
python3 -m venv --system-site-packages venv                   # criou a venv
pip install "tensorflow[and-cuda]==2.18.0"                    # 45 pacotes
pip install "keras==3.6.0"                                    # corrigiu model.save
pip install pytest                                            # 3 pacotes
python scripts/prepare_data.py --data-dir data                # baixou/gerou o MNIST
sbatch slurm/check_gpu.slurm → 27254
sbatch slurm/mnist_cpu.slurm → 27255
sbatch slurm/mnist_gpu.slurm → 27256
sbatch --export=ALL,TF_DEVICE=cpu slurm/mnist_gpu.slurm → 27257
```

## 15. Aprovações recebidas

| Gate | Data | Escopo | Decisão |
|---|---|---|---|
| A1 | 2026-12-11 | planejamento do ambiente e do estudo de caso | APROVADO |
| A2 | 2026-12-11 | gravar manifesto e concretizar | APROVADO |
| A3 | 2026-12-11 | `spack install` (resultou no-op) | APROVADO |
| A4 | 2026-12-11 | submeter 4 jobs (3 cenários + validação de GPU) | APROVADO |

Detalhe em [`INSTALLATION-LOG.md`](INSTALLATION-LOG.md).

## 16. Testes realizados

| Teste | Resultado | Evidência |
|---|---|---|
| `bash -n` em todos os `.sh` e `.slurm` | OK | saída "SINTAXE OK" |
| `sbatch --test-only` × 3 | OK, alocação coerente | jobs 27251–27253 simulados |
| `pytest tests -q` | **17 passed** | 6.41 s |
| Smoke test (import → dados → treino → save → eval → predict → compare) | OK | `results/smoke/` |
| `check_tensorflow.py --device cpu` | OK, GPU mascarada | `results/smoke/check_tensorflow.json` |

## 17. Resultados

Medidos e documentados em [`docs/RESULTS.md`](docs/RESULTS.md) §1:

- smoke CPU: 1 época, acurácia de validação 0,7820, de teste 0,7520 (500 amostras);
- inferência `teste[0]`: real 7, predito 7, confiança 0,8785;
- 17 testes automatizados aprovados.

**Nenhum resultado de GPU existe ainda.** Nenhum speedup foi calculado.

## 18. Problemas encontrados

| ID | Problema | Resolução |
|---|---|---|
| P-1 | `spack -e envs/...` falhou por CWD herdado | usar caminho absoluto; documentado em TROUBLESHOOTING §1 |
| P-2 | `model.save()` → `ValueError: NoneType copy mode not allowed` | Keras 3.16 × NumPy 1.26.4; fixado `keras==3.6.0` |
| P-3 | `ModuleNotFoundError: No module named 'utils'` em `compare_results.py` | `sys.path` apontava para `scripts/`, corrigido para `src/` |
| P-4 | SHA-256 esperado do MNIST estava errado no script | hash correto: `731c5ac6...b673d1` |
| P-5 | Restrição de rede descoberta tardiamente (só `mgt1`) | guardas em `prepare_data.py` e `bootstrap-venv.sh` |

## 19. Soluções adotadas

- ADR-001: TensorFlow via wheel oficial em venv sobre a view do Spack.
- ADR-002: `target=zen` para reutilizar a árvore existente.
- ADR-003: dataset preparado só em `mgt1`, com guarda anti-download em job.
- ADR-004: `keras==3.6.0` para manter NumPy 1.26.4 do Spack.
- ADR-005: cenário B (CPU no nó GPU) para isolar o efeito do dispositivo.

## 20. Pendências

| ID | Pendência | Como resolver |
|---|---|---|
| PEND-001 | Jobs 27254–27257 ainda `PENDING` | `squeue -u $USER` e aguardar |
| PEND-002 | Uso efetivo da GPU não validado | `cat results/gpu-check-*/check_gpu.json` → esperar `"result": "PASS"` |
| PEND-003 | Comparação CPU × GPU com dados completos | `python scripts/compare_results.py --results-dir results` |
| PEND-004 | `docs/RESULTS.md` §1.3 e §3 com números reais | preencher após PEND-003 |
| PEND-005 | `VALIDATION-REPORT.md` V5/V6 marcados `PENDENTE` | atualizar com evidência do job |
| PEND-006 | Sem réplicas por cenário | executar cada cenário ≥ 3× se variância importar |
| PEND-007 | `docs/memorial-skill.md` e outros docs deletados no working tree | decidir se restaura (`git restore docs/`) — **não feito por este agente** |
| PEND-008 | `envs/` e `README.md`/`HANDOFF.md` não commitados | `git add` + commit quando o usuário pedir |

## 21. Restrições ativas

1. **Sem Internet** em `bartolomeu-dias`, `vasco-da-gama`, `pedro-alvares-cabral`.
2. Não executar `spack concretize/install/spec` em nó de cálculo.
3. Não medir desempenho no nó de login.
4. Não escrever em `/opt/software/spack`.
5. Não cancelar jobs de terceiros; há **1 único nó GPU** com 2 GPUs.
6. Não usar `sudo`.
7. Commits apenas quando solicitados.

## 22. Próximas ações recomendadas

```bash
cd /home/william.vianna/spack/env-skill/envs/tensorflow-hpc

# 1. Estado real da fila (não confie neste documento para itens dinâmicos)
squeue -u "$USER"

# 2. Se terminaram, coletar evidência
sacct -j 27254,27255,27256,27257 --format=JobID,JobName,Partition,State,Elapsed,ExitCode
cat results/gpu-check-*/check_gpu.json
cat results/c-job*/check_gpu.json

# 3. Consolidar
source scripts/env-common.sh
python scripts/compare_results.py --results-dir results

# 4. Atualizar docs/RESULTS.md §1.3 e §3 e VALIDATION-REPORT.md V5/V6
```

Se `check_gpu.json` não trouxer `"result": "PASS"`, **não** reporte speedup:
o cenário C não é comparável. Consulte `docs/TROUBLESHOOTING.md` §5 e §13.

## Validação do estado real antes de agir

```bash
ls -la envs/tensorflow-hpc/spack.lock
ls envs/tensorflow-hpc/.spack-env/view/bin | head
envs/tensorflow-hpc/venv/bin/python -c "import tensorflow as tf; print(tf.__version__)"
ls -lh envs/tensorflow-hpc/data/mnist.npz
git -C /home/william.vianna/spack/env-skill status --short
```
