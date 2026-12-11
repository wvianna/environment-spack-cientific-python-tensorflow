# Comparação CPU × GPU — MNIST / TensorFlow

> Gerado automaticamente por `scripts/compare_results.py` a partir dos
> `metadata.json` e `metrics.json` de cada execução. Nenhum número é estimado.

Gerado em: 2026-12-11T16:22:39-03:00

## 1. Metodologia

| Item | Valor |
|---|---|
| Repetições por execução | 3 (mínimo para desvio padrão amostral) |
| Estimador central | mediana entre repetições |
| Dispersão | desvio padrão amostral (n−1) e coeficiente de variação |
| Intervalo de confiança | 95%, distribuição *t* de Student |
| Speedup | $S = T_{CPU}/T_{GPU}$ com propagação de incerteza |
| Aquecimento | 20 batches via `model.fit` (mesmo caminho do laço medido) |
| Threads | derivados de `SLURM_CPUS_PER_TASK`, nunca do shell de submissão |

## 2. Tabela consolidada

| Execução | Cenário | Disp. | Nó | Part. | Job | Épocas | Batch | Threads | Rep. | Tempo total (s) | s | CV % | IC95 total (s) | Acurácia teste |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b-job27274 | B — CPU no nó GPU (pedro-alvares-cabral) | /CPU:0 | pedro-alvares-cabral | gpu | 27274 | 5 | 128 | 8 | 3 | **21.59** | 0.21 | 0.95 | 21.09–22.11 | 0.9895 |
| c-job27273 | C — GPU (pedro-alvares-cabral, partição gpu) | /GPU:0 | pedro-alvares-cabral | gpu | 27273 | 5 | 128 | 8 | 3 | **5.24** | 0.02 | 0.37 | 5.18–5.28 | 0.9912 |
| cpuA-job27272 | A — CPU (vasco-da-gama, partição cpu) | /CPU:0 | vasco-da-gama | cpu | 27272 | 5 | 128 | 8 | 3 | **20.76** | 0.48 | 2.31 | 19.53–21.91 | 0.9895 |

Legenda: **negrito** = mediana usada na comparação; `s` = desvio padrão amostral; `CV` = coeficiente de variação (dispersão relativa).

## 3. Estatística detalhada

| Execução | Métrica | n | Mediana | Média | s | CV % | Mín | Máx | IC95 |
|---|---|---|---|---|---|---|---|---|---|
| b-job27274 | tempo total (s) | 3 | 21.595 | 21.599 | 0.205 | 0.95 | 21.396 | 21.807 | 21.089–22.109 |
| b-job27274 | regime estacionário (s) | 3 | 17.143 | 17.221 | 0.143 | 0.83 | 17.133 | 17.387 | 16.865–17.578 |
| b-job27274 | acurácia de validação | 3 | 0.986300 | 0.986300 | 0.000000 | 0.00 | 0.986300 | 0.986300 | 0.986300–0.986300 |
| c-job27273 | tempo total (s) | 3 | 5.235 | 5.231 | 0.019 | 0.37 | 5.209 | 5.247 | 5.183–5.279 |
| c-job27273 | regime estacionário (s) | 3 | 4.103 | 4.099 | 0.020 | 0.49 | 4.077 | 4.117 | 4.049–4.149 |
| c-job27273 | acurácia de validação | 3 | 0.987100 | 0.987200 | 0.000200 | 0.02 | 0.987100 | 0.987500 | 0.986600–0.987800 |
| cpuA-job27272 | tempo total (s) | 3 | 20.758 | 20.724 | 0.479 | 2.31 | 20.228 | 21.185 | 19.533–21.914 |
| cpuA-job27272 | regime estacionário (s) | 3 | 16.427 | 16.494 | 0.498 | 3.02 | 16.032 | 17.022 | 15.256–17.731 |
| cpuA-job27272 | acurácia de validação | 3 | 0.986300 | 0.986300 | 0.000000 | 0.00 | 0.986300 | 0.986300 | 0.986300–0.986300 |

## 4. Speedup

Consideradas apenas execuções com **mesmas épocas, mesmo batch size e
mesmo número de amostras de treino**. Execuções incompatíveis aparecem na
seção 5 e não entram na razão.

$$ S = \frac{T_{CPU}}{T_{GPU}} = \frac{21.59}{5.24} = 4.12\times $$

Par usado: **b-job27274** (CPU) vs **c-job27273** (GPU) — mesmo nó (isola o dispositivo).

- **IC 95% do speedup:** 4.08× – 4.17×
- Incerteza relativa propagada: **±1.0%**

Propagação usada (primeira ordem):

$$ \frac{\sigma_S}{S} = \sqrt{\left(\frac{\sigma_{CPU}}{T_{CPU}}\right)^2 + \left(\frac{\sigma_{GPU}}{T_{GPU}}\right)^2} $$

- Diferença percentual de tempo (GPU vs CPU): **-75.76%**
- Speedup em regime estacionário (épocas 2+): **4.18×**

### Grupos comparáveis

> O par principal usa a execução em CPU do **mesmo nó** da GPU quando
> existe: assim a razão isola o dispositivo, não a diferença entre nós.

| Escopo | Execução CPU | Execução GPU | Rep. | Mediana CPU (s) | Mediana GPU (s) | Speedup | IC95 | CV CPU | CV GPU |
|---|---|---|---|---|---|---|---|---|---|
| mesmo nó (isola o dispositivo) | b-job27274 | c-job27273 | 3 | 21.59 | 5.24 | **4.12×** | 4.08–4.17 | 0.9 | 0.4 |
| nós diferentes (inclui hardware da máquina) | cpuA-job27272 | c-job27273 | 3 | 20.76 | 5.24 | **3.96×** | 3.87–4.06 | 2.3 | 0.4 |

## 5. Execuções excluídas da comparação de tempo

Nenhuma — todas as execuções tinham configuração comparável.

## 6. Figuras

![loss_curves](comparison/loss_curves.png)
![accuracy_curves](comparison/accuracy_curves.png)
![training_time](comparison/training_time.png)
![repetitions_scatter](comparison/repetitions_scatter.png)
![speedup](comparison/speedup.png)

## 7. Como interpretar

- O speedup compara **tempo total de treino**, não o tempo de um único kernel.
- Tempos incluem validação ao final de cada época.
- **CV < 5%** indica medição estável; CV alto significa contenção do nó ou
  variabilidade térmica, e o intervalo de confiança alarga na proporção.
- Um IC95% que contém 1,0× significa que o ganho não é distinguível de ruído
  com o número de repetições usado.
- Cenários com número de amostras ou threads diferente não são comparáveis.
- GPU mais rápida não é regra: modelos minúsculos e batch pequeno podem
  favorecer a CPU.
