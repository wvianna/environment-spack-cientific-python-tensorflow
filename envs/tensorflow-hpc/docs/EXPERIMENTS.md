# Experimentos — metodologia da comparação CPU × GPU

> Esta é a **metodologia vigente** (versão 2, 2026-12-11). A versão 1 foi
> descartada: media com `OMP_NUM_THREADS` herdado do shell (oversubscription),
> aquecimento que não traçava a função de validação e apenas uma execução por
> cenário, o que impedia estimar dispersão.

## 1. Pergunta

> Neste cluster, com este modelo e estes hiperparâmetros, quanto a GPU NVIDIA A2
> acelera o treinamento em relação à CPU — e essa diferença é distinguível do
> ruído de medição?

A segunda parte da pergunta é o que exige repetições e estatística.

## 2. Cenários

| Exp. | Partição | Nó esperado | Dispositivo TF | CPUs | Como é forçado |
|---|---|---|---|---|---|
| A | `cpu` | `bartolomeu-dias` ou `vasco-da-gama` | `/CPU:0` | 8 | `CUDA_VISIBLE_DEVICES=""` |
| B | `gpu` | `pedro-alvares-cabral` | `/CPU:0` | 8 | `TF_DEVICE=cpu` |
| C | `gpu` | `pedro-alvares-cabral` | `/GPU:0` | 8 | `--gres=gpu:1`, sem mascarar |

**Os três cenários usam 8 CPUs.** Isso é deliberado:

- **A × B** isola a diferença entre nós de CPU (mesmo dispositivo, máquinas
  diferentes);
- **B × C** isola o efeito do dispositivo (mesma máquina, mesmo número de CPUs).

Na versão 1, A usava 16 CPUs contra 8 de B/C, o que contaminava a leitura de A.

## 3. Variáveis controladas

| Variável | Como é garantida |
|---|---|
| Dados | `data/mnist.npz`, split determinístico com semente 1234, SHA-256 verificado |
| Amostras | 50 000 treino / 10 000 validação / 10 000 teste |
| Arquitetura | mesma função `build_cnn` para os três cenários |
| Hiperparâmetros | `epochs=5`, `batch_size=128`, `lr=1e-3`, `dropout=0.3` |
| Semente | `--seed 1234`; `tf.keras.utils.set_random_seed` a cada repetição |
| Threads | `--threads "$SLURM_CPUS_PER_TASK"` → 8 nos três cenários |
| Ambiente Python | mesma venv, mesmo `requirements.lock.txt`, mesmo `spack.lock` |
| Estratégia de medição | aquecimento descartado + `fit(epochs=5)` cronometrado por callback |

## 4. Controle de threads (correção da versão 1)

O defeito da versão 1: `sbatch` exporta o ambiente do shell de submissão, e um
`source scripts/env-common.sh` feito em `mgt1` (64 CPUs) exportou
`OMP_NUM_THREADS=64`. Jobs de 8 CPUs rodaram com 64 threads — oversubscription
silenciosa, tempos não comparáveis.

Três defesas independentes agora:

1. `scripts/env-common.sh` deriva `OMP_NUM_THREADS` de `SLURM_CPUS_PER_TASK`
   dentro de alocação, ignorando valor herdado;
2. `src/utils.py::resolve_threads` aplica a mesma precedência em Python e
   registra a origem (`--threads`, `SLURM_CPUS_PER_TASK`, `config`, `nproc`);
3. `src/utils.py::setup_tensorflow_runtime` fixa
   `set_intra_op_parallelism_threads` **programaticamente**, o que vale mesmo se
   uma variável de ambiente escapar.

O `metadata.json` grava `hyperparameters.threads` e `threads_source`; o
`slurm-context.txt` grava `omp_num_threads`. A verificação de consistência é:
`threads == SLURM_CPUS_PER_TASK`.

## 5. Aquecimento e medição (correção da versão 1)

Na versão 1 o aquecimento usava `train_on_batch`, que **não** traça a
`tf.function` usada por `fit`. A época 1 carregava compilação e retraçado —
custo proporcionalmente enorme no GPU (6,29 s vs 1,15 s nas seguintes). Além
disso, `fit(epochs=1)` em laço retraça a cada chamada, porque o Keras recompila
quando o número de passos muda.

Estrutura vigente, por repetição:

```text
1. build_cnn (semente fixa)
2. fit(epochs=1) sobre o conjunto COMPLETO, com validation_data
   -> aquecimento: traça treino e validação, cria slots do Adam
   -> registrado em timing.repetitions[].warmup_seconds, NÃO somado ao total
3. fit(epochs=N, callbacks=[EpochTimer])
   -> um único grafo, sem retraçado entre épocas
   -> total medido + tempo por época via callback
```

Verificação empírica (CPU, 6 000 amostras): épocas 1–4 = 0,822 / 0,717 / 0,767 /
0,727 s. A dispersão entre épocas caiu de ~5× (versão 1) para ~14%.

Consequência documentada: o modelo treina **N+1** épocas por repetição (a de
aquecimento é descartada do tempo e das métricas). Todos os cenários fazem o
mesmo, então a comparação permanece simétrica.

## 6. Repetições e estatística

Cada execução roda `repeats: 3` treinos completos, do zero, com a mesma semente.

| Métrica | Como é calculada | Por que |
|---|---|---|
| Mediana | `statistics.median` | robusta a um pico de contenção do nó compartilhado |
| Desvio padrão | amostral, n−1 graus de liberdade | estima dispersão real |
| CV | `s / x̄ × 100` | dispersão relativa; compara execuções de durações diferentes |
| IC 95% | `x̄ ± t(df=n−1) · s/√n` | faixa plausível da média |
| Speedup | `mediana_CPU / mediana_GPU` | razão entre estimadores centrais |
| Incerteza do speedup | `σ_S/S = √((σc/Tc)² + (σg/Tg)²)` | propagação de primeira ordem |

Com n=3, `t(2) = 4,303`. A tabela de valores críticos está em
`scripts/compare_results.py` (`T_CRITICAL_95`), evitando dependência de SciPy.

**Critério de conclusão:** se o IC 95% do speedup contiver 1,0×, o ganho não é
distinguível de ruído com o número de repetições usado — e o relatório diz isso
em vez de afirmar superioridade.

Testes da própria estatística: `tests/test_statistics.py` (14 casos), incluindo
conferência à mão de `describe()` e da propagação de incerteza.

## 7. Execução

```bash
cd ~/spack/env-skill/envs/tensorflow-hpc
mkdir -p logs

sbatch slurm/mnist_cpu.slurm                                      # A: 8 CPUs
sbatch slurm/mnist_gpu.slurm                                      # C: 8 CPUs + gpu:1
sbatch --export=ALL,TF_DEVICE=cpu \
       --job-name=tf-mnist-gpunode-cpu slurm/mnist_gpu.slurm      # B: 8 CPUs, sem GPU
```

Custo estimado: 3 repetições × (1 aquecimento + 5 épocas). No CPU, ~5 s/época →
~90 s por job; no GPU, ~1,2 s/época → ~25 s. Todos com `--time=01:00:00`.

## 8. Ordem de leitura recomendada

1. `check_gpu.json` → `"result": "PASS"` (sem isso, C não é comparável).
2. `slurm-context.txt` → `omp_num_threads` igual ao `cpus` alocado.
3. `metadata.json` → `hyperparameters.threads`, `epochs`, `batch_size`.
4. `results/COMPARISON.md` → estatística e speedup com IC.
5. `results/comparison/repetitions_boxplot.png` → dispersão visual.

## 9. Invariantes de medição

1. Mede-se **treinamento**; import, leitura de dados e avaliação ficam fora.
2. O aquecimento acontece antes do cronômetro e não entra no total.
3. Uma época = uma passagem completa por 50 000 imagens.
4. Nenhuma medição de desempenho no nó de login.
5. `results/smoke/` nunca entra na comparação de tempo.

## 10. Limitações declaradas

- Nós são compartilhados: contenção de terceiros não é controlável. Mitigação:
  mediana + desvio padrão + CV registrado.
- n=3 é o mínimo estatístico, não uma amostra grande. Os intervalos serão
  largos — isso é honesto e fica visível no relatório.
- O MNIST é pequeno: o custo fixo por época pesa, e o speedup tende a ser menor
  que em modelos maiores.
- Driver NVIDIA (`550.54.14`) e bibliotecas do wheel não são fixados pelo
  projeto; são apenas registrados.
