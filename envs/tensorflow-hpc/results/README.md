# Resultados das execuções

Este diretório guarda a saída de cada execução de treinamento, avaliação e
inferência. **Não é versionado** (exceto este README) porque é grande e
regenerável.

## Estrutura por execução

```
results/<run>/
├── model.keras                 # modelo treinado (formato Keras v3)
├── history.json                # por repetição: métricas e tempos por época
├── metadata.json               # nó, job, partição, dispositivo, threads, estatística
├── config.json                 # hiperparâmetros efetivamente usados
├── model_summary.txt           # arquitetura e contagem de parâmetros
├── check_tensorflow.json       # dispositivos vistos pelo TensorFlow
├── check_gpu.json              # (cenário GPU) memória + utilização real
├── slurm-context.txt           # job id, nó, CPUs, GRES, threads, data
├── metrics.json                # acurácia, matriz de confusão, métricas por classe
├── classification_report.txt   # precisão/recall/F1 por dígito
├── confusion_matrix.png
├── misclassified.png           # erros com rótulo real, predito e confiança
├── prediction.json + .png      # inferência de amostra individual
└── COMPARISON.md               # relatório comparativo (gerado)
```

Pasta adicional:

```
results/comparison/
├── summary.json                # tabela consolidada + estatística + speedup
├── loss_curves.png
├── accuracy_curves.png
├── training_time.png           # mediana com barra de desvio padrão
├── repetitions_scatter.png     # dispersão das 3 repetições
└── speedup.png                 # speedup com intervalo de confiança
```

## Execuções válidas (metodologia v2)

| Diretório | Job | Cenário | Repetições | Mediana (s) | CV % |
|---|---|---|---|---|---|
| `cpuA-job27272/` | 27272 | A — CPU em `vasco-da-gama` | 3 | 20,758 | 2,31 |
| `b-job27274/` | 27274 | B — CPU em `pedro-alvares-cabral` | 3 | 21,595 | 0,95 |
| `c-job27273/` | 27273 | C — GPU em `pedro-alvares-cabral` | 3 | 5,235 | 0,37 |
| `gpu-check-27254/` | 27254 | validação de uso da GPU | — | — | — |

Todas com `ExitCode 0:0` e `omp_num_threads=8` (igual às 8 CPUs alocadas).

## Convenção de nomes

| Prefixo | Cenário | Significado |
|---|---|---|
| `cpuA-job<ID>` | A | CPU na partição `cpu` |
| `b-job<ID>` | B | CPU no nó GPU (`TF_DEVICE=cpu`) |
| `c-job<ID>` | C | GPU no nó GPU |
| `gpu-check-<ID>` | — | validação de uso efetivo da GPU |
| `smoke` | — | teste funcional rápido (nunca entra na comparação) |

O prefixo é apenas rótulo: `compare_results.py` classifica cada execução pelos
campos `device_used`, `slurm.partition` e `node` do `metadata.json`.

## Regra

> Um diretório de resultados sem `metadata.json` não é evidência.
> Os tempos só são comparáveis se o `metadata.json` registrar nó, partição,
> dispositivo, **threads**, número de repetições e versões.

## Histórico

- **2026-12-11, v1** — descartada. `OMP_NUM_THREADS=64` em jobs de 8 CPUs,
  aquecimento ineficaz, uma execução por cenário. Diretórios removidos.
- **2026-12-11, v2** — vigente. 3 repetições, threads derivados da alocação,
  aquecimento completo, estatística com desvio padrão e IC 95%.

## Como gerar a comparação

```bash
cd ~/spack/env-skill/envs/tensorflow-hpc
source scripts/env-common.sh
python scripts/compare_results.py --results-dir results
```

`results/COMPARISON.md` é sobrescrito a cada execução do comando e sempre
reflete o estado atual dos diretórios.
