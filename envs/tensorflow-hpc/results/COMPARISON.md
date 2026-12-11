# Comparação CPU × GPU — MNIST / TensorFlow

> Gerado automaticamente por `scripts/compare_results.py` a partir dos
> `metadata.json` e `metrics.json` de cada execução. Nenhum número é estimado.

Gerado em: 2026-12-11T15:02:39-03:00

## Tabela consolidada

| Execução | Cenário | Dispositivo | Nó | Partição | Job | GPU | Épocas | Batch | Tempo total (s) | Tempo/época (s) | Acurácia val | Acurácia teste |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b-job27257 | B — CPU no nó GPU (pedro-alvares-cabral) | /CPU:0 | pedro-alvares-cabral | gpu | 27257 | NVIDIA A2 | 5 | 128 | 26.81 | 5.361 | 0.9862 | 0.9897 |
| c-job27256 | C — GPU (pedro-alvares-cabral, partição gpu) | /GPU:0 | pedro-alvares-cabral | gpu | 27256 | NVIDIA A2 | 5 | 128 | 11.11 | 2.222 | 0.9884 | 0.9911 |
| smoke | A — CPU (mgt1, partição -) | /CPU:0 | mgt1 | - | - | - | 1 | 128 | 0.89 | 0.893 | 0.7820 | 0.7520 |

## Speedup

Calculado apenas entre execuções com **mesmas épocas, mesmo batch size e
mesmo número de amostras de treino**. Execuções incompatíveis são listadas
na seção *Execuções excluídas* e não entram na razão.

$$ \text{Speedup} = \frac{T_{CPU}}{T_{GPU}} = \frac{26.81}{11.11} = 2.41\times $$

- Diferença percentual de tempo (GPU vs melhor CPU): **-58.55%**

### Regime estacionário (épocas 2 em diante)

A época 1 inclui compilação e retraçado do grafo, custo que no GPU é
desproporcional. Excluí-la mostra o desempenho de regime:

$$ S_{est} = \frac{21.21}{4.82} = 4.40\times $$

### Grupos comparáveis

| Épocas | Batch | Amostras de treino | Execuções CPU | Execuções GPU | Speedup |
|---|---|---|---|---|---|
| 5 | 128 | 50000 | b-job27257 | c-job27256 | 2.41× |

### Execuções excluídas da comparação de tempo

| Execução | Motivo |
|---|---|
| smoke | amostras reduzidas (limit_train=2000) |

## Figuras

![loss_curves](comparison/loss_curves.png)
![accuracy_curves](comparison/accuracy_curves.png)
![training_time](comparison/training_time.png)
![speedup](comparison/speedup.png)

## Como interpretar

- O speedup compara **tempo total de treino**, não o tempo de um único kernel.
- Tempos incluem validação ao final de cada época.
- Cenários com número de amostras diferente (ex.: smoke test) não são comparáveis.
- GPU mais rápida não é regra: modelos minúsculos, batch pequeno e custo de
  transferência CPU→GPU podem favorecer a CPU.
