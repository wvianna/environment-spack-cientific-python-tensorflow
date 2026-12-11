# Comparação CPU × GPU — MNIST / TensorFlow

> Gerado automaticamente por `scripts/compare_results.py` a partir dos
> `metadata.json` e `metrics.json` de cada execução. Nenhum número é estimado.

Gerado em: 2026-12-11T14:45:46-03:00

## Tabela consolidada

| Execução | Cenário | Dispositivo | Nó | Partição | Job | GPU | Épocas | Batch | Tempo total (s) | Tempo/época (s) | Acurácia val | Acurácia teste |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b-job27257 | B — CPU no nó GPU (pedro-alvares-cabral) | /CPU:0 | pedro-alvares-cabral | gpu | 27257 | NVIDIA A2 | 5 | 128 | 26.81 | 5.361 | 0.9862 | 0.9897 |
| c-job27256 | C — GPU (pedro-alvares-cabral, partição gpu) | /GPU:0 | pedro-alvares-cabral | gpu | 27256 | NVIDIA A2 | 5 | 128 | 11.11 | 2.222 | 0.9884 | 0.9911 |
| smoke | A — CPU (mgt1, partição -) | /CPU:0 | mgt1 | - | - | - | 1 | 128 | 0.89 | 0.893 | 0.7820 | 0.7520 |

## Speedup

$$ \text{Speedup} = \frac{T_{CPU}}{T_{GPU}} = \frac{0.89}{11.11} = 0.08\times $$

- Diferença percentual de tempo (GPU vs melhor CPU): **+1144.55%**

## Figuras

![loss_curves](comparison/loss_curves.png)
![accuracy_curves](comparison/accuracy_curves.png)
![speedup](comparison/speedup.png)

## Como interpretar

- O speedup compara **tempo total de treino**, não o tempo de um único kernel.
- Tempos incluem validação ao final de cada época.
- Cenários com número de amostras diferente (ex.: smoke test) não são comparáveis.
- GPU mais rápida não é regra: modelos minúsculos, batch pequeno e custo de
  transferência CPU→GPU podem favorecer a CPU.
