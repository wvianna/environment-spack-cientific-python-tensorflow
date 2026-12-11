# Resultados

> Este arquivo é um **registro vivo**. A seção 1 contém apenas o que foi
> efetivamente medido. A seção 2 registra o que está pendente e por quê.
> Nenhum número de GPU é estimado ou previsto aqui.

Última atualização: 2026-12-11 15:05 (BRT)

## 1. Resultados medidos

### 1.1 Smoke test no nó de login (funcional, NÃO é medição de desempenho)

Executado em `mgt1`, `OMP_NUM_THREADS=8`, 1 época, 2 000 amostras de treino,
500 de validação e 500 de teste. Serve para provar que o encadeamento funciona.

| Métrica | Valor |
|---|---|
| TensorFlow | 2.18.0 (build CUDA 12.5.1, cuDNN 9) |
| Keras | 3.6.0 |
| Dispositivos | `['CPU:0']` (sem GPU no nó de login) |
| Perda (época 1, treino) | 1.5529 |
| Acurácia (treino) | 0.5690 |
| Perda (validação) | 0.7583 |
| Acurácia (validação) | 0.7820 |
| Tempo da época | 0.893 s |
| Acurácia de teste (500 amostras) | 0.7520 |
| Macro-F1 | 0.7349 |
| Inferência `teste[0]` | real 7, predito 7, confiança 0.8785 |

**Não use estes tempos para comparação CPU × GPU.** O conjunto é reduzido, o
número de CPUs é arbitrário e o nó é de gerenciamento.

Artefatos: `results/smoke/` (`metadata.json`, `history.json`, `metrics.json`,
`confusion_matrix.png`, `misclassified.png`, `prediction.png`,
`COMPARISON.md`, `model.keras`).

### 1.2 Testes automatizados

```text
17 passed in 6.41s
```

Cobrem: integridade e formato dos splits, normalização, separação
train/val/test, arquitetura do modelo, uma época em CPU, soma das
probabilidades, persistência (salvar → recarregar → predição idêntica) e
inferência em lote.

### 1.3 Experimentos A / B / C

| Cenário | Job | Estado | Tempo total | Acurácia de teste |
|---|---|---|---|---|
| A — CPU em nó de CPU | 27255 | `PENDENTE` (Resources) | — | — |
| B — CPU no nó GPU | 27257 | `PENDENTE` (Priority) | — | — |
| C — GPU no nó GPU | 27256 | `PENDENTE` (Priority) | — | — |
| Validação de GPU | 27254 | `PENDENTE` (Resources) | — | — |

Submetidos em 2026-12-11 ~14:32 BRT, com os parâmetros de
[`EXPERIMENTS.md`](EXPERIMENTS.md). A fila fica com eles até que o usuário
retome a sessão; os jobs foram deixados intencionalmente na fila.

Estado registrado no encerramento da sessão (15:05 BRT): os quatro jobs
permanecem `PENDING` — `27254`/`27255` por `Resources`, `27256`/`27257` por
`Priority`. Nenhum foi cancelado.

Os jobs `27254`–`27257` foram validados antes com `sbatch --test-only`, que
devolveu alocação coerente:

```text
Job 27251 to start ... using 16 processors on nodes bartolomeu-dias in partition cpu
Job 27252 to start ... using 8 processors on nodes pedro-alvares-cabral in partition gpu
Job 27253 to start ... using 4 processors on nodes pedro-alvares-cabral in partition gpu
```

## 2. O que falta e como fechar

| Passo | Comando | Resultado esperado |
|---|---|---|
| 1. Conferir a fila | `squeue -u $USER` | os 4 jobs com `COMPLETED` ou `RUNNING` |
| 2. Ver o histórico | `sacct -j 27254,27255,27256,27257 --format=JobID,JobName,State,Elapsed,ExitCode` | `ExitCode 0:0` |
| 3. Confirmar uso da GPU | `cat results/c-job*/check_gpu.json` | `"result": "PASS"` |
| 4. Gerar a comparação | `python scripts/compare_results.py --results-dir results` | `results/COMPARISON.md` + figuras |
| 5. Preencher a tabela | seção 1.3 deste arquivo | números reais |

Se algum job falhar, o `.err` correspondente em `logs/` traz a causa; consulte
[`TROUBLESHOOTING.md`](TROUBLESHOOTING.md).

## 3. Como preencher a tabela de resultados

Depois de `compare_results.py`, copiar de `results/comparison/summary.json`
para a tabela abaixo, sem arredondar além do que o arquivo traz:

| Cenário | Nó | Dispositivo | Job | Épocas | Batch | Tempo total (s) | Tempo/época (s) | Acurácia val | Acurácia teste |
|---|---|---|---|---|---|---|---|---|---|
| A | | | | | | | | | |
| B | | | | | | | | | |
| C | | | | | | | | | |

E o speedup:

$$S = \frac{T_{CPU}}{T_{GPU}}$$

## 4. Critérios de validade do resultado

Um resultado só é reportável quando:

1. os três cenários usaram **50 000** amostras de treino (não smoke);
2. `Epochs = 5`, `batch_size = 128`, `seed = 1234` idênticos;
3. o `metadata.json` de cada execução tem `node`, `slurm.job_id`,
   `physical_devices` e `timing`;
4. o cenário C registrou `check_gpu.json` com `"result": "PASS"`;
5. a acurácia de teste dos três cenários é compatível (diferença explicável por
   não-determinismo de GPU, não por dados diferentes).

Se (5) falhar, o problema não é desempenho — é o experimento.
