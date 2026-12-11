# HANDOFF — `envs/tensorflow-hpc`

> Última atualização: **2026-12-11 16:25 BRT**
> Nó de trabalho: `mgt1` · Agente: GitHub Copilot
> **Metodologia v2 concluída: 3 cenários × 3 repetições, todos `COMPLETED` (0:0).**
> Speedup medido: **4,12× (IC95 4,08–4,17)** no mesmo nó. Fila vazia.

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
├── tests/{test_data,test_model,test_inference,test_statistics}.py
├── results/README.md
├── docs/{ARCHITECTURE,SPACK-ENVIRONMENT,TENSORFLOW-BASICS,EXPERIMENTS,RESULTS,TROUBLESHOOTING}.md
└── article/
    ├── main.tex · references.bib · README.md · .gitignore
    ├── sections/{introduction,literature,methodology,results,discussion,conclusion}.tex
    ├── figures/fig-{tempo,rep,speedup,loss,acc,confusao}.png
    ├── check_numbers.py            (verifica números do texto contra os JSON)
    └── build/main.pdf              (21 páginas, não versionado)
```

## 13. Arquivos modificados (fora do ambiente)

| Arquivo | Alteração |
|---|---|
| `README.md` (raiz) | título/intro ajustados; `envs/` descrito como produto da skill; seção nova de `tensorflow-hpc`; seção `sci-python` marcada como histórica; nome da skill corrigido |
| `.gitignore` (raiz) | regras para `envs/*/venv/`, `.spack-env/`, `logs/`, `results/*/`, `data/*.npz` e `envs/*/article/build/` |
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
sbatch slurm/check_gpu.slurm → 27254            # COMPLETED 19 s, PASS
sbatch slurm/mnist_cpu.slurm → 27255            # PENDING (Resources)
sbatch slurm/mnist_gpu.slurm → 27256            # COMPLETED 41 s
sbatch --export=ALL,TF_DEVICE=cpu slurm/mnist_gpu.slurm → 27257   # COMPLETED 48 s
rm logs/slurm-tf-mnist-gpu-27256.{out,err}      # removeu logs de medição inválida
rm logs/slurm-tf-mnist-gpunode-cpu-27257.{out,err}
```

## 15. Aprovações recebidas

| Gate | Data | Escopo | Decisão |
|---|---|---|---|
| A1 | 2026-12-11 | planejamento do ambiente e do estudo de caso | APROVADO |
| A2 | 2026-12-11 | gravar manifesto e concretizar | APROVADO |
| A3 | 2026-12-11 | `spack install` (resultou no-op) | APROVADO |
| A4 | 2026-12-11 | submeter 4 jobs (3 cenários + validação de GPU) | APROVADO |
| A5 | 2026-12-11 | remover logs dos jobs com medição inválida | APROVADO — "apagar apenas os logs, manter os results" |
| A6 | 2026-12-11 | reescrever metodologia e reexecutar com 3 repetições | APROVADO — "confira a metodologia... Descarte os testes anteriores" |

Detalhe em [`INSTALLATION-LOG.md`](INSTALLATION-LOG.md).

## 16. Testes realizados

| Teste | Resultado | Evidência |
|---|---|---|
| `bash -n` em todos os `.sh` e `.slurm` | OK | saída "SINTAXE OK" |
| `sbatch --test-only` × 3 | OK, alocação coerente | simulado |
| `pytest tests -q` | **31 passed** | 6,73 s |
| treino completo × 3 cenários × 3 repetições | OK, `ExitCode 0:0` | jobs 27272/27273/27274 |
| Uso efetivo da GPU (job 27273) | `PASS`, 92% de utilização | `results/c-job27273/check_gpu.json` |
| Mascaramento de GPU no cenário B (27274) | OK, `physical_devices=['CPU:0']` | `results/b-job27274/metadata.json` |
| Threads = CPUs alocados | OK nos 3 jobs | `omp_num_threads=8`, `cpus=8` |
| Reproducibilidade cruzada | A e B deram acurácia idêntica | 0,9895 e 105 erros em nós diferentes |
| Guarda anti-download em job | OK, abortou com mensagem | teste com `SLURM_JOB_ID=99999` |

## 17. Resultados (metodologia v2)

Medidos e documentados em [`docs/RESULTS.md`](docs/RESULTS.md).

| Cenário | Job | Nó | Mediana (s) | s | CV % | IC95 (s) | Acurácia teste |
|---|---|---|---|---|---|---|---|
| A — CPU | 27272 | `vasco-da-gama` | 20,758 | 0,479 | 2,31 | 19,53–21,91 | 0,9895 |
| B — CPU no nó GPU | 27274 | `pedro-alvares-cabral` | 21,595 | 0,205 | 0,95 | 21,09–22,11 | 0,9895 |
| C — GPU | 27273 | `pedro-alvares-cabral` | 5,235 | 0,019 | 0,37 | 5,18–5,28 | 0,9912 |

- **Speedup principal B×C = 4,12× (IC95 4,08–4,17, ±1,0%)** — mesmo nó, isola o dispositivo.
- Referência A×C = 3,96× (IC95 3,87–4,06) — inclui diferença de hardware entre nós.
- Regime estacionário (épocas 2–5): 4,18×.
- GPU confirmada: driver 550.54.14, cc 8.6, 92% de utilização.
- Acurácia de teste equivalente: GPU 0,9912 vs CPU 0,9895 (+0,17 p.p.).
- A e B produziram números **idênticos** → dados, semente e código reprodutíveis.

Esses resultados estão consolidados no artigo científico em
[`article/`](article/) (21 páginas, autor William da Silva Vianna), com três
diagramas TikZ e seis figuras geradas a partir dos `metadata.json`/`metrics.json`.
`article/check_numbers.py` verifica que os 27 números publicados conferem com os
artefatos — nenhum valor é estimado.

## 18. Problemas encontrados

| ID | Problema | Resolução |
|---|---|---|
| P-1 | `spack -e envs/...` falhou por CWD herdado | usar caminho absoluto; documentado em TROUBLESHOOTING §1 |
| P-2 | `model.save()` → `ValueError: NoneType copy mode not allowed` | Keras 3.16 × NumPy 1.26.4; fixado `keras==3.6.0` |
| P-3 | `ModuleNotFoundError: No module named 'utils'` em `compare_results.py` | `sys.path` apontava para `scripts/`, corrigido para `src/` |
| P-4 | SHA-256 esperado do MNIST estava errado no script | hash correto: `731c5ac6...b673d1` |
| P-5 | Restrição de rede descoberta tardiamente (só `mgt1`) | guardas em `prepare_data.py` e `bootstrap-venv.sh` |
| P-6 | `compare_results.py` incluía o smoke test no speedup (gerava `0,08×`) | comparação agora exige épocas/batch/amostras idênticos; incompatíveis vão para "excluídas" |
| P-7 | Figura `training_time.png` nunca era gerada (chave `total_seconds` em vez de `total_train_seconds`) | chave corrigida; figura presente em `results/comparison/` |
| P-8 | `OMP_NUM_THREADS=64` herdado do shell em jobs de 8 CPUs | `env-common.sh` deriva de `SLURM_CPUS_PER_TASK`; `utils.resolve_threads` + `set_intra_op_parallelism_threads` |
| P-9 | Aquecimento com `train_on_batch` não traçava a função de validação; `fit(epochs=1)` em laço retraçava a cada chamada | aquecimento com `fit` completo + `validation_data`; medição em um único `fit(epochs=N)` com callback |
| P-10 | Speedup escolhia o nó de CPU errado como referência | par principal agora exige mesmo nó; A×C aparece como referência secundária |

## 19. Soluções adotadas

- ADR-001: TensorFlow via wheel oficial em venv sobre a view do Spack.
- ADR-002: `target=zen` para reutilizar a árvore existente.
- ADR-003: dataset preparado só em `mgt1`, com guarda anti-download em job.
- ADR-004: `keras==3.6.0` para manter NumPy 1.26.4 do Spack.
- ADR-005: cenário B (CPU no nó GPU) para isolar o efeito do dispositivo.
- ADR-006: 3 repetições por cenário + mediana, desvio padrão, CV e IC 95%.
- ADR-007: cronometragem por callback dentro de um único `fit(epochs=N)`.

## 20. Pendências

| ID | Pendência | Como resolver |
|---|---|---|
| PEND-001 | Ampliar n se a variância importar | hoje n=3; CV 0,37–2,31% já indica estabilidade |
| PEND-002 | `docs/memorial-skill.md` e outros docs deletados no working tree | decidir se restaura (`git restore docs/`) — **não feito por este agente** |
| PEND-003 | `envs/` e `README.md`/`HANDOFF.md` não commitados | `git add` + commit quando o usuário pedir |
| PEND-004 | Modelos maiores / batch maior | mudança de escopo: exige novo Gate A5 |
| PEND-005 | Consumo de energia e utilização média da GPU | apenas pico foi medido |
| PEND-006 | Artigo não submetido a venue | `article/build/main.pdf` pronto; definir congresso/periódico e adaptar template |

Nenhuma pendência bloqueia a conclusão: os 10 critérios do memorial estão
satisfeitos com evidência, e o artigo científico foi produzido.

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

# 2. Evidência dos jobs da medição vigente
sacct -j 27272,27273,27274 --format=JobID,JobName,Partition,State,Elapsed,ExitCode
cat results/c-job27273/check_gpu.json          # PASS, 92% de utilização
grep omp_num_threads results/*/slurm-context.txt

# 3. Regenerar o relatório estatístico
source scripts/env-common.sh
python scripts/compare_results.py --results-dir results

# 4. Repetir os experimentos, se necessário
sbatch slurm/mnist_cpu.slurm
sbatch slurm/mnist_gpu.slurm
sbatch --export=ALL,TF_DEVICE=cpu --job-name=tf-mnist-gpunode-cpu slurm/mnist_gpu.slurm
```

Regras ao interpretar:

- Sem `"result": "PASS"` no `check_gpu.json`, **não** reporte speedup.
- Sem `omp_num_threads` igual ao `--cpus-per-task`, o tempo não é consolidado.
- Sem `repeats >= 3`, não há desvio padrão — o relatório marca n=1.
- O par principal do speedup é o de **mesmo nó** (B×C); A×C é referência.
- Consulte `docs/TROUBLESHOOTING.md` §5 e §13 para GPU e fila.

## Validação do estado real antes de agir

```bash
ls -la envs/tensorflow-hpc/spack.lock
ls envs/tensorflow-hpc/.spack-env/view/bin | head
envs/tensorflow-hpc/venv/bin/python -c "import tensorflow as tf; print(tf.__version__)"
ls -lh envs/tensorflow-hpc/data/mnist.npz
ls -d envs/tensorflow-hpc/results/*/
git -C /home/william.vianna/spack/env-skill status --short
```
