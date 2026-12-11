# VALIDATION-REPORT — tensorflow-hpc

> Regra aplicada: nenhum `APROVADO` sem log ou artefato citado.
> Ausência de hardware = `PENDENTE`, nunca `APROVADO`.
> Metodologia v2 (3 repetições, threads derivados da alocação).

Data: 2026-12-11 · Nós: `mgt1` (login), `vasco-da-gama` (cpu),
`pedro-alvares-cabral` (gpu)

## 1. Sumário

| # | Verificação | Status | Evidência |
|---|---|---|---|
| 1 | Python executa no ambiente | `APROVADO` | `python -V` → 3.11.7 |
| 2 | TensorFlow pode ser importado | `APROVADO` | `results/*/check_tensorflow.json` |
| 3 | TensorFlow lista dispositivos | `APROVADO` | `results/c-job27273/check_gpu.json` (CPU+GPU) |
| 4 | Treino funciona em CPU | `APROVADO` | jobs 27272, 27274 — 3 repetições cada |
| 5 | Treino funciona em GPU | `APROVADO` | job 27273 — 3 repetições, `ExitCode 0:0` |
| 6 | GPU efetivamente utilizada | `APROVADO` | `check_gpu.json` → `PASS`, 92% de utilização |
| 7 | Modelo salva e carrega | `APROVADO` | `results/*/model.keras` + `test_inference.py` |
| 8 | Inferência funciona | `APROVADO` | `results/*/prediction.json` |
| 9 | Métricas de avaliação produzidas | `APROVADO` | `results/*/metrics.json` (10 000 amostras) |
| 10 | Resultados comparáveis | `APROVADO` | `results/COMPARISON.md` — 4,12× (IC95 4,08–4,17) |
| 11 | Threads coerentes com a alocação | `APROVADO` | `omp_num_threads=8` com `cpus=8` nos três jobs |
| 12 | Dispersão quantificada | `APROVADO` | CV 0,37–2,31%; s e IC95 em `COMPARISON.md` |

**12 aprovados, 0 reprovados, 0 pendentes.**

O item 11 estava `REPROVADO` na rodada anterior; a correção em
`env-common.sh`, `utils.resolve_threads` e `utils.setup_tensorflow_runtime` foi
validada em campo.

## 2. Ambiente

```text
versão     : 2.18.0
Keras      : 3.6.0
build CUDA : 12.5.1
cuDNN      : 9
dispositivos (login) : ['CPU:0']
dispositivos (nó GPU) : ['CPU:0', 'GPU:0']
```

`requirements.lock.txt` fixa 45 pacotes pip; `spack.lock` fixa a base
científica. `keras==3.6.0` é deliberado (ADR-004): Keras ≥ 3.16 exige NumPy ≥ 2
para `model.save()`, e o NumPy 1.26.4 vem da árvore Spack.

## 3. GPU: uso efetivo

Job `27273` (cenário C), `results/c-job27273/check_gpu.json`:

```text
result     : PASS
GPU        : NVIDIA A2, GPU-385b9e19-…, driver 550.54.14, 15356 MiB, cc 8.6
CUDA       : build 12.5.1, cuDNN 9
memória    : peak 64,0 MB (TensorFlow); 336 MB pelo nvidia-smi
utilização : máximo 92% durante train_on_batch
```

Critério de `PASS` (ambos satisfeitos):

1. `get_memory_info("GPU:0")["peak"] > 0` → 64 MB;
2. `max_utilization_percent > 0` **ou** `max_memory_used_mb > 0` → 92% / 336 MB.

Detecção isolada não promove para `PASS`.

Mascaramento verificado no cenário B (job 27274, mesmo nó com GPU):
`CUDA_VISIBLE_DEVICES=''` e `physical_devices=['CPU:0']`.

## 4. Metodologia validada

| Controle | Verificação | Resultado |
|---|---|---|
| Threads = CPUs alocados | `slurm-context.txt` dos 3 jobs | 8 = 8 ✔ |
| Origem das threads registrada | `metadata.json` | `threads_source="--threads"` ✔ |
| Repetições | `metadata.json` | `repeats=3`, 3 entradas em `timing.repetitions` ✔ |
| Semente constante | `history.json` comparações | A e B deram acurácia idêntica ✔ |
| Aquecimento fora do total | `timing.repetitions[].warmup_seconds` presente | ✔ |
| Época 1 sem retraçado | épocas 1 vs 2–5 | +2,8% a +3,9% (v1 era 5,5×) ✔ |

O aquecimento passou a usar `fit(epochs=1)` sobre o conjunto completo com
`validation_data`, e a medição usa um único `fit(epochs=5)` com callback de
cronometragem — sem retraçado entre épocas.

## 5. Suíte automatizada

```text
$ python -m pytest tests -q
...............................                                          [100%]
31 passed in 6.73s
```

| Arquivo | Testes | Cobre |
|---|---|---|
| `tests/test_data.py` | 6 | splits, tamanhos 50k/10k/10k, shape, faixa `[0,1]`, ausência de sobreposição, erro sem arquivo |
| `tests/test_model.py` | 6 | shapes, loss, 1 época em CPU, softmax soma 1, summary |
| `tests/test_inference.py` | 5 | salvar/recarregar preserva predições, classe válida, lote |
| `tests/test_statistics.py` | 14 | `describe()` conferido à mão, n=1 sem dispersão inventada, `t(2)=4,303`, precedência de threads, propagação de incerteza do speedup, exclusão de configurações incompatíveis |

## 6. Verificações estáticas

| Item | Resultado |
|---|---|
| `bash -n` em todos os `.sh` e `.slurm` | OK |
| `sbatch --test-only` | OK |
| `spack -e "$ENV" find` | todas as specs `[+]` |
| `.gitignore` cobre `venv/`, `data/*.npz`, `logs/`, `results/*/`, `.spack-env/` | OK |
| Guarda anti-download em job | OK (abortou com `SLURM_JOB_ID` simulado) |

## 7. Limitações

1. n=3 por cenário — mínimo para desvio padrão amostral.
2. Nós compartilhados: contenção não controlável; mitigada por mediana e CV.
3. Aquecimento treina 1 época extra descartada; simétrico entre cenários.
4. Driver NVIDIA e libs do wheel são registrados, não fixados.
5. Acurácia de C difere de A/B em 0,17 p.p. — compatível com não-determinismo do
   cuDNN, não com dados diferentes (A e B deram números idênticos).

## 8. Como reproduzir

```bash
cd ~/spack/env-skill/envs/tensorflow-hpc
source scripts/env-common.sh
python -m pytest tests -q
sbatch slurm/mnist_cpu.slurm
sbatch slurm/mnist_gpu.slurm
sbatch --export=ALL,TF_DEVICE=cpu --job-name=tf-mnist-gpunode-cpu slurm/mnist_gpu.slurm
python scripts/compare_results.py --results-dir results
```

Conferir em cada nova execução: `check_gpu.json` → `PASS`,
`slurm-context.txt` → `omp_num_threads` igual ao `cpus` alocado.
