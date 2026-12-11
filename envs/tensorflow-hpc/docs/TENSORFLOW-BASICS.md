# TensorFlow — o mínimo necessário para entender este projeto

Documento didático. Explica o que cada script faz e por quê, sem exigir
conhecimento prévio de TensorFlow.

## 1. O que é TensorFlow

TensorFlow é uma biblioteca para computação numérica em tensores (arrays
multidimensionais) com **diferenciação automática**. Neste projeto, ele é
usado para treinar uma rede neural que reconhece dígitos manuscritos.

Três camadas de API aparecem no código:

| Camada | O que é | Onde aparece |
|---|---|---|
| TensorFlow | grafo, dispositivos, runtime CUDA | `import tensorflow as tf` |
| Keras | API de alto nível (camadas, `fit`, `save`) | `tf.keras` |
| Este projeto | dados, modelo, treino, avaliação | `src/` |

## 2. Dispositivo: CPU e GPU

```python
tf.config.list_physical_devices()      # o que existe
tf.config.list_logical_devices("GPU")  # o que pode ser usado
```

**Detectar não é usar.** Um nó pode ter GPU e o TensorFlow rodar em CPU por
três motivos comuns:

1. `CUDA_VISIBLE_DEVICES` vazio ou apontando para um índice inexistente;
2. versão do driver insuficiente para o CUDA do wheel;
3. código sem `with tf.device("/GPU:0")` e operações sem kernel GPU.

Por isso o projeto tem `scripts/check_gpu.py`, que mede **memória alocada** e
**utilização** durante treino real. Ver a seção 8.

### Como forçar CPU

`src/utils.py::configure_device_env` faz:

```python
os.environ["CUDA_VISIBLE_DEVICES"] = ""   # esconde todas as GPUs
os.environ["NVIDIA_VISIBLE_DEVICES"] = "void"
```

Isso precisa acontecer **antes** de `import tensorflow`: o runtime CUDA é
inicializado no primeiro import e ignora mudanças posteriores. É por isso que
`train.py` faz o parse dos argumentos antes de importar o TensorFlow.

## 3. O fluxo de treinamento

```mermaid
flowchart LR
    A["dados brutos<br/>uint8 0-255"] --> B["normalizar<br/>float32 / 255"]
    B --> C["modelo<br/>camadas"]
    C --> D["forward<br/>predição"]
    D --> E["loss<br/>entropia cruzada"]
    E --> F["backward<br/>gradientes"]
    F --> G["otimizador<br/>Adam atualiza pesos"]
    G --> D
```

Uma **época** é uma passagem completa pelo conjunto de treino. Um **batch** é o
subconjunto processado antes de cada atualização de pesos.

### Por que a validação fica separada

| Split | Papel | Pode influenciar o treino? |
|---|---|---|
| `train` | ajusta os pesos | sim |
| `val` | mostra a generalização época a época | não ajusta pesos, mas influencia decisões |
| `test` | mede o resultado final | **não** |

Se você escolher hiperparâmetros olhando o conjunto de teste, ele deixa de ser
uma medida independente. O projeto respeita essa separação: `train.py` só vê
`train` e `val`; `evaluate.py` só vê `test`.

## 4. A arquitetura

`src/model.py::build_cnn`:

```text
Input(28,28,1)
  Conv2D(32, 3x3, relu)      → 26x26x32
  MaxPooling2D(2x2)          → 13x13x32
  Conv2D(64, 3x3, relu)      → 11x11x64
  MaxPooling2D(2x2)          → 5x5x64
  Flatten                    → 1600
  Dense(128, relu)           → 128
  Dropout(0.3)
  Dense(10, softmax)         → 10 probabilidades
```

Por que esta arquitetura:

- **Convoluções** exploram estrutura local (bordas, curvas) e compartilham
  pesos — poucos parâmetros, boa acurácia no MNIST.
- **Pooling** reduz a resolução e dá tolerância a pequenos deslocamentos.
- **Dropout** reduz overfitting num modelo pequeno.
- **Softmax** transforma 10 números em probabilidades que somam 1.
- É grande o suficiente para a GPU ter trabalho e pequena o suficiente para
  treinar em minutos.

## 5. Hiperparâmetros

`configs/mnist.yaml`:

| Parâmetro | Valor | Efeito |
|---|---|---|
| `seed` | 1234 | reprodutibilidade do split e da inicialização |
| `epochs` | 5 | passagens completas pelo treino |
| `batch_size` | 128 | amostras por atualização de pesos |
| `learning_rate` | 0.001 | tamanho do passo do Adam |
| `warmup_batches` | 20 | batches descartados antes de medir |
| `dropout` | 0.3 | fração de neurônios desativados |

`batch_size` afeta diretamente o spread CPU × GPU: batches maiores dão mais
paralelismo e favorecem a GPU; batches mínimos podem tornar a CPU competitiva.

## 6. Medição de tempo: o que é honesto comparar

`train.py` mede **um `fit(epochs=N)` contínuo**, com um callback registrando o
instante de fim de cada época. Vantagens:

- o tempo por época fica registrado, não só o total;
- a variância entre épocas aparece;
- um outlier (I/O, contenção) não contamina a média silenciosamente;
- **não há retraçado entre épocas** — o grafo é compilado uma única vez, como no
  uso real.

Chamar `fit(epochs=1)` em laço parece equivalente, mas não é: o Keras recompila
a `tf.function` quando o número de passos muda, e a primeira chamada arrastaria
custo de compilação. O aquecimento usa `fit` completo com `validation_data`
justamente para traçar as funções de treino **e** de validação antes do
cronômetro.

O que **não** é medido como tempo de treino:

- import do TensorFlow;
- download/leitura inicial dos dados;
- aquecimento (registrado à parte em `timing.repetitions[].warmup_seconds`);
- avaliação e inferência.

Sem essa separação, o "speedup" compararia coisas diferentes.

### Speedup e incerteza

$$S = \frac{T_{CPU}}{T_{GPU}}$$

`S > 1` significa GPU mais rápida. `compare_results.py` usa a **mediana** de
3 repetições para cada lado e propaga a incerteza:

$$\frac{\sigma_S}{S} = \sqrt{\left(\frac{\sigma_{CPU}}{T_{CPU}}\right)^2 + \left(\frac{\sigma_{GPU}}{T_{GPU}}\right)^2}$$

O relatório mostra o intervalo de 95% do speedup. Se ele contiver 1,0×, o ganho
não é distinguível de ruído amostral.

## 7. Persistência do modelo

```python
model.save("model.keras")                          # formato Keras v3
model = tf.keras.models.load_model("model.keras")  # restaura pesos e arquitetura
```

O teste `tests/test_inference.py` verifica que a predição antes e depois do
ciclo salvar/recarregar é idêntica (`np.allclose`). Sem esse teste, um modelo
"salvo" pode estar apenas serializando a arquitetura sem os pesos.

## 8. Como saber que a GPU foi realmente usada

Três evidências independentes, todas em `scripts/check_gpu.py`:

| Evidência | Como é obtida | Falha típica que detecta |
|---|---|---|
| GPU visível | `nvidia-smi -L` + `tf.config.list_physical_devices("GPU")` | `CUDA_VISIBLE_DEVICES` vazio |
| Memória alocada | `tf.config.experimental.get_memory_info("GPU:0")["peak"]` | operações executando em CPU |
| Utilização > 0 | amostragem de `nvidia-smi --query-gpu=utilization.gpu` durante o treino | GPU visível mas ociosa |

Resultado é `PASS` só com (memória alocada **e** utilização > 0). Caso
contrário, `INCONCLUSIVO` — nunca `PASS` por suposição.

## 9. Erros comuns e o que significam

| Mensagem | Significado | Ação |
|---|---|---|
| `failed call to cuInit: CUDA_ERROR_NO_DEVICE` | nenhuma GPU visível | normal em CPU; em GPU, checar `CUDA_VISIBLE_DEVICES` e `--gres` |
| `Unable to register cuFFT factory` | aviso benigno de registro duplicado | ignorar |
| `ValueError: NoneType copy mode not allowed` no `model.save` | Keras 3.16 exige NumPy ≥ 2 | fixar `keras==3.6.0` |
| `This TensorFlow binary is optimized to use available CPU instructions` | aviso de build | ignorar; o wheel usa AVX2, o cluster tem AVX2 |
| `OSError: libcudart.so.12: cannot open shared object file` | `LD_LIBRARY_PATH` sem os wheels NVIDIA | `source scripts/env-common.sh` |

Mais casos em [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md).
