# Experimentos — metodologia da comparação CPU × GPU

## 1. Pergunta que os experimentos respondem

> Neste cluster, com este modelo e estes hiperparâmetros, quanto a GPU NVIDIA A2
> acelera o treinamento em relação à CPU?

Não é "GPU é sempre mais rápida". A resposta depende de modelo, batch size,
volume de dados, custo de transferência e do hardware de cada nó.

## 2. Os três cenários

| Exp. | Partição | Nó esperado | Dispositivo TF | Como é forçado | O que isola |
|---|---|---|---|---|---|
| A | `cpu` | `bartolomeu-dias` ou `vasco-da-gama` | `/CPU:0` | `CUDA_VISIBLE_DEVICES=""` | referência de CPU em nó de CPU |
| B | `gpu` | `pedro-alvares-cabral` | `/CPU:0` | `TF_DEVICE=cpu` → `CUDA_VISIBLE_DEVICES=""` | efeito do dispositivo no **mesmo nó** |
| C | `gpu` | `pedro-alvares-cabral` | `/GPU:0` | `--gres=gpu:1`, sem mascarar | ganho da GPU |

### Por que o cenário B existe

Sem B, um ganho de C sobre A mistura dois efeitos:

- dispositivo (CPU → GPU);
- hardware do nó (CPU do nó GPU pode ser mais rápida/lenta ou mais/menos ocupada).

B e C rodam no mesmo nó físico, com os mesmos 8 CPUs e o mesmo `OMP_NUM_THREADS`.
A razão `T_B / T_C` é atribuível ao dispositivo. A razão `T_A / T_B` revela
diferenças entre os nós.

## 3. Variáveis controladas

| Variável | Como é mantida constante |
|---|---|
| Dados | mesmo `data/mnist.npz`, split determinístico com semente 1234 |
| Arquitetura | `configs/mnist.yaml`, mesma função `build_cnn` |
| Hiperparâmetros | `epochs=5`, `batch_size=128`, `lr=1e-3`, `dropout=0.3` |
| Semente | `--seed 1234`; `tf.keras.utils.set_random_seed` |
| Amostras | 50 000 treino / 10 000 validação / 10 000 teste |
| Binário/ambiente | mesma venv, mesmo `requirements.lock.txt`, mesmo `spack.lock` |
| Aquecimento | 20 batches descartados antes de medir |
| Estratégia de medição | `fit(epochs=1)` por época, `perf_counter` |

O que **não** é perfeitamente controlado, e está registrado como limitação:

- **CPUs por job**: A pede 16, B e C pedem 8 (o nó GPU tem 64 CPUs e é
  compartilhado). Isso favorece A na comparação A × C.
- **Contenção**: os nós são compartilhados com outros usuários. O grau de
  ocupação no momento do job é registrado em `slurm-context.txt` e não pode ser
  removido.
- **Clock/turbo**: variação térmica e de frequência do EPYC 7302.
- **Driver NVIDIA**: não é fixado pelo projeto; a versão é registrada em
  `metadata.json`.

Para reduzir o efeito de A, a conclusão principal do relatório deve usar
**B × C**. A × B serve para diagnóstico.

## 4. Invariantes de medição

1. Mede-se **treinamento**, não import, não leitura de dados, não avaliação.
2. O warm-up acontece **antes** do cronômetro da época 1.
3. O tempo total é a soma das épocas medidas (não inclui warm-up).
4. Uma época = uma passagem completa por 50 000 imagens.
5. Nenhum job mede desempenho no nó de login.

## 5. Execução

### 5.1 Validação barata primeiro

```bash
mkdir -p logs
sbatch slurm/check_gpu.slurm        # 4 CPUs, 16 GB, 1 GPU, 15 min
```

Verifica `nvidia-smi`, alocação de memória e utilização > 0 durante treino
sintético. Se falhar, os demais cenários não têm sentido.

### 5.2 Cenário A

```bash
sbatch slurm/mnist_cpu.slurm                                      # 16 CPUs, 32 GB, 60 min
```

### 5.3 Cenário C

```bash
sbatch slurm/mnist_gpu.slurm                                      # 8 CPUs, 32 GB, gpu:1, 60 min
```

### 5.4 Cenário B

```bash
sbatch --export=ALL,TF_DEVICE=cpu --job-name=tf-mnist-gpunode-cpu \
       slurm/mnist_gpu.slurm                                      # 8 CPUs, 32 GB, gpu:1, 60 min
```

O `--gres=gpu:1` é mantido de propósito: garante que o job caia no nó GPU e que
a GPU esteja alocada — mas o código a esconde. Assim B e C disputam o mesmo tipo
de recurso e ficam comparáveis.

### 5.5 Validar sem consumir fila

```bash
sbatch --test-only slurm/mnist_cpu.slurm
sbatch --test-only slurm/mnist_gpu.slurm
```

## 6. O que cada job faz

```mermaid
flowchart TD
    A["sbatch"] --> B["Slurm aloca nó/CPUs/GRES"]
    B --> C["cd $SLURM_SUBMIT_DIR<br/>valida spack.yaml"]
    C --> D["source scripts/env-common.sh"]
    D --> E["grava slurm-context.txt"]
    E --> F{"TF_DEVICE"}
    F -->|gpu| G["check_gpu.py<br/>memória + utilização"]
    F -->|cpu| H["check_tensorflow.py<br/>CUDA deve estar invisível"]
    G --> I{"data/mnist.npz<br/>existe?"}
    H --> I
    I -->|não| J["exit 4<br/>sem download"]
    I -->|sim| K["train.py --device ..."]
    K --> L["evaluate.py"]
    L --> M["predict.py"]
    M --> N["compare_results.py"]
    N --> O["results/&lt;run&gt;/"]
```

Códigos de saída dos jobs:

| Código | Significado |
|---|---|
| 0 | concluído |
| 2 | `TF_DEVICE` inválido |
| 3 | submetido fora de `envs/tensorflow-hpc` |
| 4 | `data/mnist.npz` ausente (nunca tenta baixar) |
| ≠ 0 | falha em qualquer etapa, com `set -euo pipefail` |

## 7. Metadados gravados por execução

`results/<run>/metadata.json`:

```json
{
  "node": "pedro-alvares-cabral",
  "slurm": {"job_id": "27256", "partition": "gpu", "cpus_per_task": "8"},
  "device_requested": "gpu",
  "cuda_visible_devices": "0",
  "physical_devices": ["CPU:0", "GPU:0"],
  "gpus_nvidia_smi": [{"name": "NVIDIA A2", "driver_version": "...", "memory.total": "16384"}],
  "versions": {"tensorflow": "2.18.0", "cuda_build": "12.5.1", "cudnn_build": "9"},
  "system": {"omp_num_threads": "8", "tf_intra_op": "8"},
  "hyperparameters": {"epochs": 5, "batch_size": 128, "train_samples": 50000},
  "timing": {"warmup_seconds": 1.2, "total_train_seconds": 42.7, "mean_epoch_seconds": 8.5}
}
```

Sem esses campos, o número de segundos não é comparável com outro.

## 8. Como interpretar o resultado

| Resultado | Interpretação |
|---|---|
| `S ≈ 1` | modelo pequeno demais para a GPU compensar o overhead; CPU competitiva |
| `S > 1` | GPU mais rápida; ganho cresce com modelo e batch |
| `S < 1` | GPU mais lenta — comum em modelos minúsculos ou batch mínimo |

Sempre verificar antes:

1. A acurácia de teste dos cenários é equivalente? Se a GPU deu acurácia muito
   diferente, algo além do dispositivo mudou — investigue antes de reportar
   speedup.
2. A GPU foi confirmadamente usada no cenário C? (`check_gpu.json`)
3. O número de amostras é o mesmo nos três cenários? Smoke tests **não** servem
   para comparação de tempo.

## 9. Limitações declaradas

- Nós compartilhados: sem controle de contenção de terceiros.
- Cenário A usa 16 CPUs contra 8 de B/C: comparar A × C penaliza a GPU.
- Sem réplicas: cada cenário foi planejado para 1 execução. Variância real
  exigiria ≥ 3 repetições; o projeto registra a limitação em vez de inventar
  intervalo de confiança.
- O MNIST é pequeno: o custo de transferência CPU→GPU é relevante e reduz o
  speedup em relação a datasets grandes.
