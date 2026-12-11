# VALIDATION-REPORT — tensorflow-hpc

> Regra aplicada: nenhum `APROVADO` sem log ou artefato citado.
> Ausência de hardware = `PENDENTE`, nunca `APROVADO`.

Data: 2026-12-11 · Nó das validações locais: `mgt1`

## 1. Sumário

| # | Verificação | Status | Evidência |
|---|---|---|---|
| 1 | Python executa no ambiente | `APROVADO` | `python -V` → 3.11.7 |
| 2 | TensorFlow pode ser importado | `APROVADO` | `results/smoke/check_tensorflow.json` |
| 3 | TensorFlow lista dispositivos | `APROVADO` | idem (`physical_devices: ["CPU:0"]`) |
| 4 | Treino pequeno funciona em CPU | `APROVADO` | `results/smoke/history.json` |
| 5 | Treino funciona em GPU | `PENDENTE` | job 27254/27256 na fila |
| 6 | GPU efetivamente utilizada | `PENDENTE` | requer `check_gpu.json` do nó GPU |
| 7 | Modelo salva e carrega | `APROVADO` | `results/smoke/model.keras` + `test_inference.py` |
| 8 | Inferência funciona | `APROVADO` | `results/smoke/prediction.json` |
| 9 | Métricas de avaliação produzidas | `APROVADO` | `results/smoke/metrics.json` |
| 10 | Resultados podem ser comparados | `APROVADO` (mecanismo) | `results/smoke/COMPARISON.md` |

Total local: **8 aprovados, 0 reprovados, 2 pendentes**.

## 2. Detalhe das validações executadas

### V1 — Python do ambiente

```text
$ venv/bin/python -V
Python 3.11.7
```

`venv/bin/python` é um symlink para o Python do Spack na view, com `RPATH` para
as bibliotecas da árvore (`readelf -d` confirmado).

Arquivo: `requirements.lock.txt` registra 45 pacotes pip.

### V2/V3 — TensorFlow e dispositivos

```text
versão     : 2.18.0
Keras      : 3.6.0
build CUDA : True
CUDA build : 12.5.1
cuDNN build: 9
solicitado : cpu
físicos    : ['CPU:/physical_device:CPU:0']
GPUs       : nenhuma
CUDA_VISIBLE_DEVICES=''
RESULTADO: OK (somente CPU disponível)
```

O `CUDA_VISIBLE_DEVICES=''` prova que o mascaramento para CPU funciona mesmo em
nó que tenha GPU — é o mecanismo testado em campo no cenário B.

### V4 — Treino em CPU

Smoke test, 1 época, 2 000 amostras:

```text
[train] treino=2000 validação=500
[train] warm-up: 2 batches em 1.062s
[train] época 1/1 loss=1.5529 acc=0.5690 val_loss=0.7583 val_acc=0.7820 tempo=0.893s
[train] tempo total de treino: 0.893s (0.893s/época)
```

> Este número **não** valida desempenho: conjunto reduzido, nó de login.

### V5/V6 — GPU (PENDENTE)

Não executável em `mgt1` (`nvidia-smi` falha por ausência de driver/dispositivo).
Delegado aos jobs:

| Job | Script | Evidência esperada |
|---|---|---|
| 27254 | `slurm/check_gpu.slurm` | `results/gpu-check-27254/check_gpu.json` com `"result": "PASS"` |
| 27256 | `slurm/mnist_gpu.slurm` | `results/c-job27256/check_gpu.json` |

`check_gpu.py` exige **duas** condições simultâneas para `PASS`:

1. `tf.config.experimental.get_memory_info("GPU:0")["peak"] > 0`
   (memória alocada no dispositivo);
2. `max_utilization_percent > 0` **ou** `max_memory_used_mb > 0` amostrados por
   `nvidia-smi` durante `train_on_batch`.

Detecção isolada **não** promove para `PASS`.

### V7 — Persistência

`results/smoke/model.keras` criado e recarregado por `evaluate.py` e
`predict.py`. Além disso, `tests/test_inference.py::test_modelo_pode_ser_recarregado`
compara predições antes e depois com `np.allclose(atol=1e-6)`.

### V8 — Inferência

```text
[predict] entrada: teste[0]
[predict] rótulo real: 7
[predict] predição: 7 (0.8785)
[predict]   classe 7: 0.8785
[predict]   classe 9: 0.0446
[predict]   classe 2: 0.0176
```

Artefatos: `prediction.json`, `prediction.png`.

### V9 — Métricas de avaliação

```text
[evaluate] amostras de teste=500
[evaluate] acurácia de teste = 0.7520
[evaluate] macro-F1 = 0.7349
```

Artefatos: `metrics.json` (matriz de confusão 10×10, métricas por classe),
`confusion_matrix.png`, `classification_report.txt`, `misclassified.png`.

### V10 — Comparação

`scripts/compare_results.py` executado sobre `results/smoke`, gerando
`COMPARISON.md` com tabela, aviso explícito de que o speedup não é calculável
com um cenário só, e 2 figuras. O mecanismo está validado; o dado numérico
depende dos jobs.

## 3. Suíte automatizada

```text
$ python -m pytest tests -q
.................                                                        [100%]
17 passed in 6.41s
```

| Arquivo | Testes | Cobre |
|---|---|---|
| `tests/test_data.py` | 6 | splits presentes, tamanhos (50k/10k/10k), shape `(28,28,1)`, faixa `[0,1]`, ausência de sobreposição, erro claro sem arquivo, normalização |
| `tests/test_model.py` | 6 | `input_shape`, `output_shape`, params > 0, loss correta, 1 época em CPU com loss finita, softmax soma 1, summary |
| `tests/test_inference.py` | 5 | arquivo salvo existe, recarregar preserva predições, classe válida, inferência em lote, soma das probabilidades |

## 4. Verificações estáticas

| Item | Resultado |
|---|---|
| `bash -n` em todos os `.sh` e `.slurm` | OK |
| `sbatch --test-only` nos 3 scripts | OK — alocação coerente |
| `spack -e "$ENV" find` | todas as specs `[+]` (nenhuma a compilar) |
| `.gitignore` cobre `venv/`, `data/*.npz`, `logs/`, `results/*/`, `.spack-env/` | OK |

## 5. Limitações declaradas

1. Smoke test roda em `mgt1`; tempos não são evidência de desempenho.
2. GPU não validada nesta sessão — hardware ausente no nó de login.
3. Amostras reduzidas no smoke (2 000/500/500) — não comparáveis com o
   experimento completo (50 000/10 000/10 000).
4. Sem réplicas por cenário: variância não caracterizada.
5. Driver NVIDIA não registrado ainda; virá em `check_gpu.json`.

## 6. Como completar as pendências

```bash
cd ~/spack/env-skill/envs/tensorflow-hpc
squeue -u $USER
# ao terminarem:
sacct -j 27254,27255,27256,27257 --format=JobID,JobName,State,Elapsed,ExitCode
cat results/gpu-check-*/check_gpu.json
python scripts/compare_results.py --results-dir results
```

Depois, atualizar este arquivo marcando V5/V6 como `APROVADO`/`REPROVADO`
conforme o conteúdo real de `check_gpu.json`, e preencher `docs/RESULTS.md` §1.3.
