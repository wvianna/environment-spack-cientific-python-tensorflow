# tensorflow-hpc — TensorFlow no cluster Escola de Sagres

Estudo de caso didático de aprendizado de máquina com TensorFlow no cluster
HPC-IA da Escola de Sagres, incluindo comparação controlada de desempenho
entre **CPU e GPU**.

Ambiente construído aplicando a skill `spack-hpc-environment`
(Desired State → inventário somente leitura → reconciliação → instalação →
validação → handoff).

## Estado atual

| Item | Situação | Evidência |
|---|---|---|
| Ambiente Spack concretizado e instalado | `CONCLUÍDO` | `spack.yaml` + `spack.lock` |
| View com Python 3.11.7 + NumPy/Pandas/Matplotlib/sklearn | `CONCLUÍDO` | `.spack-env/view` |
| TensorFlow 2.18.0 instalado na venv | `CONCLUÍDO` | `requirements.lock.txt` |
| Import + detecção de dispositivos (CPU e GPU) | `CONCLUÍDO` | `results/*/check_tensorflow.json`, `results/c-job27273/check_gpu.json` |
| Dataset MNIST preparado no login | `CONCLUÍDO` | `data/metadata.json` |
| Treino / avaliação / inferência | `CONCLUÍDO` | `results/cpuA-job27272/`, `results/b-job27274/`, `results/c-job27273/` |
| Suíte de testes | `CONCLUÍDO` (31 passed) | `pytest tests` |
| Uso efetivo da GPU NVIDIA A2 | `CONCLUÍDO` | `check_gpu.json` → `PASS`, 92% de utilização |
| Comparação CPU × GPU com 3 repetições | `CONCLUÍDO` | **4,12× (IC95 4,08–4,17)** |

## Regra de rede deste cluster

> **Somente `mgt1` (nó de gerenciamento) tem acesso à Internet.**
> Os nós de CPU (`bartolomeu-dias`, `vasco-da-gama`) e o nó GPU
> (`pedro-alvares-cabral`) **não têm**.

Tudo que exige rede — baixar o MNIST, criar a venv, instalar pacotes — acontece
no nó de login, **antes** do Slurm. Os jobs apenas leem o que já existe em
`/home` (NFS). Detalhes em [`data/README.md`](data/README.md).

## Estrutura

```text
tensorflow-hpc/
├── spack.yaml                  # intenção declarativa (versões fixadas)
├── spack.lock                  # decisão concretizada — reprodutibilidade
├── requirements.lock.txt       # versões pip do TensorFlow e dependências
├── configs/mnist.yaml          # hiperparâmetros do experimento
├── data/                       # MNIST local (não versionado) + README
├── src/                        # utils, data, model, train, evaluate, predict
├── scripts/                    # env-common, bootstrap, checks, run, compare
├── slurm/                      # jobs CPU, GPU e validação de GPU
├── tests/                      # pytest: dados, modelo, inferência, estatística
├── results/                    # saídas por execução (não versionado)
├── docs/                       # arquitetura, ambiente, experimentos, resultados
├── article/                    # artigo científico em LaTeX (21 páginas)
├── CLUSTER-INVENTORY.md        # estado observado da infraestrutura
├── PROJECT-STATUS.md           # Desired/Observed/Plano/ADRs
├── INSTALLATION-LOG.md         # comandos, gates, desvios
├── VALIDATION-REPORT.md        # testes e evidências
└── HANDOFF.md                  # continuidade
```

## 1. Ativar o ambiente

```bash
cd ~/spack/env-skill/envs/tensorflow-hpc
source scripts/env-common.sh
```

O script ativa o ambiente Spack (quando `spack` está no `PATH`), coloca a venv
à frente no `PATH`, exporta `LD_LIBRARY_PATH` com as bibliotecas CUDA dos
wheels NVIDIA e fixa `OMP_NUM_THREADS`. Verificação:

```bash
python scripts/check_tensorflow.py --device cpu
```

## 2. Preparar os dados (uma vez, no nó de login)

```bash
python scripts/prepare_data.py --data-dir data
```

## 3. Treinar em CPU

```bash
bash scripts/run_cpu.sh
# ou, com controle explícito:
python src/train.py --device cpu --out-dir results/cpu-manual --repeats 3
```

Em medição séria, use uma alocação — nunca o nó de login:

```bash
salloc --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=32G --time=00:30:00
```

## 4. Treinar em GPU

```bash
salloc --partition=gpu --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --gres=gpu:1 --time=00:30:00
bash scripts/run_gpu.sh
```

`run_gpu.sh` valida o uso efetivo da GPU antes de treinar e aborta se o
TensorFlow não a enxergar — evita "speedup" falso medido em CPU.

## 5. Avaliar o modelo

```bash
python src/evaluate.py --out-dir results/<run>
```

Produz `metrics.json`, `confusion_matrix.png`, `classification_report.txt` e
`misclassified.png`. Usa **somente** o split de teste.

## 6. Comparar os resultados

```bash
python scripts/compare_results.py --results-dir results
```

Gera `results/COMPARISON.md` com tabela consolidada, **estatística por execução**
(mediana, desvio padrão amostral, CV, IC 95%) e speedup com incerteza propagada.
Figuras em `results/comparison/`: curvas, tempo com barra de erro, boxplot das
repetições e speedup com intervalo.

### Resultado medido (2026-12-11, 3 repetições)

| Cenário | Nó | Mediana (s) | CV % | Acurácia de teste |
|---|---|---|---|---|
| A — CPU | `vasco-da-gama` | 20,76 | 2,31 | 0,9895 |
| B — CPU no nó GPU | `pedro-alvares-cabral` | 21,59 | 0,95 | 0,9895 |
| C — GPU | `pedro-alvares-cabral` | **5,24** | 0,37 | **0,9912** |

**Speedup B×C = 4,12× (IC95 4,08–4,17)**; A×C = 3,96×. Análise em
[`docs/RESULTS.md`](docs/RESULTS.md).

## 7. Jobs Slurm

```bash
mkdir -p logs
sbatch slurm/check_gpu.slurm                                    # valida GPU (15 min)
sbatch slurm/mnist_cpu.slurm                                    # cenário A
sbatch slurm/mnist_gpu.slurm                                    # cenário C
sbatch --export=ALL,TF_DEVICE=cpu --job-name=tf-mnist-gpunode-cpu \
       slurm/mnist_gpu.slurm                                    # cenário B
```

| Cenário | Nó | Dispositivo | Para que serve |
|---|---|---|---|
| A | `bartolomeu-dias`/`vasco-da-gama` (partição `cpu`) | CPU | referência de CPU em nó de CPU |
| B | `pedro-alvares-cabral` (partição `gpu`) | CPU | mesmo nó físico da GPU, sem GPU |
| C | `pedro-alvares-cabral` (partição `gpu`) | GPU A2 | mede o ganho da GPU |

Validar sem consumir fila:

```bash
sbatch --test-only slurm/mnist_cpu.slurm
```

## 8. Testes

```bash
python -m pytest tests -q
```

Cobrem formato/normalização dos dados, arquitetura do modelo, uma época em CPU,
persistência (salvar → recarregar → predição idêntica), inferência em lote e a
**estatística do relatório** (`describe`, IC 95%, precedência de threads,
propagação de incerteza do speedup).

## Documentação

| Arquivo | Conteúdo |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | arquitetura geral e diagramas Mermaid |
| [`docs/SPACK-ENVIRONMENT.md`](docs/SPACK-ENVIRONMENT.md) | decisão Spack × wheel, versões, reprodução |
| [`docs/TENSORFLOW-BASICS.md`](docs/TENSORFLOW-BASICS.md) | tutorial do fluxo de treino e inferência |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | metodologia, cenários, controle de variáveis |
| [`docs/RESULTS.md`](docs/RESULTS.md) | resultados medidos e análise |
| [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) | erros reais e soluções |
| [`article/README.md`](article/README.md) | artigo científico em LaTeX, diagramas TikZ e compilação |

### Artigo científico

O ambiente e os experimentos são apresentados em artigo, de autoria de William da
Silva Vianna, em [`article/`](article/): manifesto, 
lock e arquitetura em camadas;
protocolo de medição com três cenários; e resultados com estatística.

```bash
cd article
latexmk -pdf -pdflatex=lualatex -interaction=nonstopmode -outdir=build main.tex
python check_numbers.py    # confere os números do texto com os artefatos
```

## Reprodutibilidade

- `spack.yaml` e `spack.lock`: mesma árvore de dependências científicas.
- `requirements.lock.txt`: mesmas versões pip.
- `configs/mnist.yaml`: mesmos hiperparâmetros.
- Semente fixa (1234) e split determinístico do MNIST com checksum verificado.
- Cada execução grava `metadata.json` com nó, job id, partição, dispositivo,
  versões de TF/CUDA/cuDNN, threads e tempos.

Sem esses metadados, um tempo medido não é evidência — é apenas um número.
