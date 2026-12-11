# Resultados das execuções

Este diretório guarda a saída de cada execução de treinamento, avaliação e
inferência. **Não é versionado** (exceto este README) porque é grande e
regenerável.

## Estrutura por execução

```
results/<run>/
├── model.keras                 # modelo treinado (formato Keras v3)
├── history.json                # loss/accuracy/tempo por época
├── metadata.json               # nó, job, partição, dispositivo, versões, tempos
├── config.json                 # hiperparâmetros efetivamente usados
├── model_summary.txt           # arquitetura e contagem de parâmetros
├── check_tensorflow.json       # dispositivos vistos pelo TensorFlow
├── check_gpu.json              # (cenário GPU) memória + utilização real
├── slurm-context.txt           # job id, nó, CPUs, GRES, data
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
├── summary.json                # tabela consolidada + speedup
├── loss_curves.png
├── accuracy_curves.png
├── training_time.png
└── speedup.png
```

## Convenção de nomes

| Prefixo | Cenário | Significado |
|---|---|---|
| `cpuA-job<ID>` | A | CPU na partição `cpu` |
| `b-job<ID>` | B | CPU no nó GPU (`TF_DEVICE=cpu`) |
| `c-job<ID>` | C | GPU no nó GPU |
| `gpu-check-<ID>` | — | validação de uso efetivo da GPU |
| `smoke` | — | teste funcional rápido (não é medição) |

O prefixo é sugestão: `compare_results.py` classifica cada execução pelos
campos `device_used` e `slurm.partition` de `metadata.json`, não pelo nome.

## Regra

> Um diretório de resultados sem `metadata.json` não é evidência.
> Os tempos só são comparáveis se o `metadata.json` registrar nó, partição,
> dispositivo, CPUs e versões.

## Como gerar a comparação

```bash
cd ~/spack/env-skill/envs/tensorflow-hpc
source scripts/env-common.sh
python scripts/compare_results.py --results-dir results
```

O relatório `results/COMPARISON.md` é sobrescrito a cada execução do comando —
ele sempre reflete o estado atual dos diretórios.
