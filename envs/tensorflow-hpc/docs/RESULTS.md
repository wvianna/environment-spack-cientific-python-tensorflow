# Resultados

> **Medição vigente: 2026-12-11, metodologia v2, 3 repetições por cenário.**
> Os resultados da rodada anterior (metodologia v1) foram **descartados**: mediam
> com `OMP_NUM_THREADS` herdado do shell e sem repetições.
> Este arquivo contém apenas o que foi efetivamente medido.

## 1. Resumo executivo

| Pergunta | Resposta medida |
|---|---|
| A GPU acelera este treino? | **Sim** — 4,12× no mesmo nó |
| O ganho é distinguível de ruído? | **Sim** — IC 95% = 4,08×–4,17× |
| A GPU degrada a qualidade? | **Não** — acurácia de teste 0,9912 (GPU) vs 0,9895 (CPU) |
| A medição é estável? | **Sim** — CV 0,37% (GPU) a 2,31% (CPU) |

## 2. Cenários e condições

Todos com 8 CPUs, `epochs=5`, `batch_size=128`, `lr=1e-3`, `seed=1234`,
50 000 amostras de treino e 3 repetições completas.

| Cenário | Job | Partição | Nó | Dispositivo | Wall time | `ExitCode` |
|---|---|---|---|---|---|---|
| A | 27272 | `cpu` | `vasco-da-gama` | `/CPU:0` | 1:36 | 0:0 |
| B | 27274 | `gpu` | `pedro-alvares-cabral` | `/CPU:0` | 1:36 | 0:0 |
| C | 27273 | `gpu` | `pedro-alvares-cabral` | `/GPU:0` | 0:52 | 0:0 |

Consistência verificada em cada execução:

- `slurm-context.txt`: `omp_num_threads=8` com `cpus=8` — **sem oversubscription**;
- `metadata.json`: `hyperparameters.threads=8`, `threads_source="--threads"`;
- `epochs`, `batch_size` e `train_samples` idênticos nos três.

## 3. Tempo de treinamento (mediana de 3 repetições)

| Cenário | Mediana (s) | s | CV % | IC 95% (s) | Mín–Máx (s) |
|---|---|---|---|---|---|
| A — CPU em nó de CPU | **20,758** | 0,479 | 2,31 | 19,533–21,914 | 20,228–21,185 |
| B — CPU no nó GPU | **21,595** | 0,205 | 0,95 | 21,089–22,109 | 21,396–21,807 |
| C — GPU no nó GPU | **5,235** | 0,019 | 0,37 | 5,183–5,279 | 5,209–5,247 |

Regime estacionário (soma das épocas 2–5):

| Cenário | Mediana (s) | s | CV % |
|---|---|---|---|
| A | 16,427 | 0,498 | 3,02 |
| B | 17,143 | 0,143 | 0,83 |
| C | 4,103 | 0,020 | 0,49 |

## 4. Speedup

$$S = \frac{T_{CPU}}{T_{GPU}}$$

| Par | Escopo | Speedup | IC 95% | Incerteza | Δ tempo |
|---|---|---|---|---|---|
| **B × C** (principal) | mesmo nó — isola o dispositivo | **4,12×** | 4,08–4,17 | ±1,0% | −75,76% |
| A × C (referência) | nós diferentes — inclui hardware | 3,96× | 3,87–4,06 | — | −74,78% |

Regime estacionário: $17,143 / 4,103 = 4,18\times$.

O par **B × C** é a conclusão principal porque mantém o mesmo nó físico. A
diferença entre 4,12× e 3,96× mede o quanto o nó `vasco-da-gama` é mais rápido
que `pedro-alvares-cabral` em CPU — não o dispositivo.

## 5. Qualidade dos modelos

Avaliação no split de teste (10 000 amostras, nunca visto no treino).

| Métrica | A (CPU) | B (CPU) | C (GPU) |
|---|---|---|---|
| Acurácia de teste | 0,9895 | 0,9895 | **0,9912** |
| Macro-F1 | 0,9894 | 0,9894 | **0,9911** |
| Erros em 10 000 | 105 | 105 | **88** |
| Acurácia de validação (mediana) | 0,9863 | 0,9863 | 0,9871 |

**Controle interno valioso:** A e B produziram números **idênticos** (0,9895 e
105 erros) em nós diferentes. Isso confirma que dados, semente e caminho de
código são reprodutíveis. A pequena diferença de C é compatível com
não-determinismo do cuDNN (escolha de algoritmo por heurística), não com dados
diferentes.

## 6. Tempo por época

Primeira repetição de cada cenário. Época 1 vs regime médio:

| Cenário | Ép. 1 | Ép. 2 | Ép. 3 | Ép. 4 | Ép. 5 | Ép. 1 vs média 2–5 |
|---|---|---|---|---|---|---|
| A | 4,276 | 4,145 | 4,097 | 4,085 | 4,099 | +3,9% |
| B | 4,397 | 4,364 | 4,273 | 4,248 | 4,259 | +3,5% |
| C | 1,054 | 1,023 | 1,019 | 1,017 | 1,020 | +2,8% |

Na metodologia v1, a época 1 do GPU custava 6,29 s contra ~1,15 s das
seguintes (5,5×). Agora o resíduo é 2,8%: o aquecimento com `fit` completo e a
cronometragem por callback dentro de um único `fit(epochs=5)` eliminaram o
retraçado.

## 7. Evidência de uso efetivo da GPU

`results/c-job27273/check_gpu.json`:

```text
result     : PASS
GPU        : NVIDIA A2, driver 550.54.14, 15356 MiB, compute capability 8.6
CUDA       : build 12.5.1, cuDNN 9
memória    : peak 64,0 MB (TensorFlow); 336 MB pelo nvidia-smi
utilização : máximo 92% durante train_on_batch
```

`PASS` exige memória alocada **e** utilização > 0 — detecção sozinha não bastava.
No cenário B, `CUDA_VISIBLE_DEVICES=''` e `physical_devices=['CPU:0']`
confirmam o mascaramento mesmo com GPU presente no nó.

## 8. Interpretação

O ganho de 4,12× é **menor** que o observado em modelos maiores, e isso tem
explicação física:

1. O modelo é pequeno (~230 mil parâmetros): pouco trabalho por passo.
2. Cada época tem 391 passos de batch 128 — overhead de lançamento de kernel
   pesa mais que em batches grandes.
3. O custo de transferência CPU→GPU é proporcional e relevante num dataset de
   11 MB.

O resultado mostra duas coisas ao mesmo tempo: a GPU é **claramente** vantajosa
neste modelo, e o ganho é **moderado** porque o problema não satura a A2.

## 9. Limitações

1. **n = 3** por cenário: mínimo para desvio padrão, insuficiente para detectar
   diferenças menores que ~1%. CV baixo (0,37–2,31%) indica que a medição é
   estável, mas o intervalo ainda é largo.
2. Nós compartilhados: contenção de terceiros não é controlável. Foi mitigada
   pela mediana e quantificada pelo CV.
3. O aquecimento treina uma época extra, descartada. Todos os cenários fazem o
   mesmo, então a comparação é simétrica — mas o modelo efetivamente treina 6
   épocas, não 5.
4. Driver e bibliotecas CUDA do wheel não são fixados pelo projeto, só
   registrados.
5. Não foi medido consumo de energia nem utilização média da GPU (apenas pico).

## 10. Reprodutibilidade

```bash
cd ~/spack/env-skill/envs/tensorflow-hpc
source scripts/env-common.sh
python scripts/compare_results.py --results-dir results   # regenera este relatório
sbatch slurm/mnist_cpu.slurm
sbatch slurm/mnist_gpu.slurm
sbatch --export=ALL,TF_DEVICE=cpu --job-name=tf-mnist-gpunode-cpu slurm/mnist_gpu.slurm
```

Artefatos por execução em `results/<run>/`; figuras em `results/comparison/`.
