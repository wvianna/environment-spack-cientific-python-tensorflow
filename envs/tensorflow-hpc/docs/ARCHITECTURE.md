# Arquitetura

## 1. Visão geral

```mermaid
flowchart TB
    subgraph User["Usuário"]
        U["Pesquisador / aluno<br/>SSH em mgt1"]
    end

    subgraph WS["Workspace — ~/spack/env-skill/envs/tensorflow-hpc"]
        SY["spack.yaml + spack.lock"]
        VENV["venv/<br/>TensorFlow 2.18.0 + CUDA 12.5"]
        VIEW[".spack-env/view<br/>Python 3.11.7, NumPy, Pandas,<br/>SciPy, Matplotlib, sklearn"]
        DATA["data/mnist.npz<br/>11 MB, /home NFS"]
        SRC["src/ + scripts/ + slurm/"]
        RES["results/<br/>metadata, métricas, figuras"]
    end

    subgraph SP["Spack 0.23.1 — /opt/software/spack (somente leitura)"]
        REPO["repositório builtin"]
        TREE["árvore gravável<br/>~/spack/linux-rocky8-zen"]
    end

    subgraph SL["Slurm 23.11.8"]
        CPU["partição cpu<br/>bartolomeu-dias<br/>vasco-da-gama"]
        GPU["partição gpu<br/>pedro-alvares-cabral<br/>2 × NVIDIA A2"]
    end

    NET["Internet<br/>(acesso APENAS em mgt1)"]

    U --> WS
    U -->|"sbatch / salloc"| SL
    SY --> SP
    REPO --> TREE
    TREE -->|"gera a view"| VIEW
    VIEW -->|"base científica"| VENV
    NET -->|"download único<br/>do MNIST"| DATA
    DATA -.->|"NFS /home"| CPU
    DATA -.->|"NFS /home"| GPU
    VENV -.->|"NFS /home"| CPU
    VENV -.->|"NFS /home"| GPU
    SRC --> CPU
    SRC --> GPU
    CPU --> RES
    GPU --> RES
```

Pontos que o diagrama fixa:

- A **seta de Internet** toca apenas `mgt1`. Nenhum nó de cálculo baixa nada.
- A venv é construída **sobre** a view do Spack, não sobre o Python do sistema.
- `/home` é NFS (4.2), então venv e dataset ficam visíveis igualmente nos três nós.
- A árvore de instalação é `~/spack`, do usuário — a árvore institucional não é
  escrita em nenhum momento.

## 2. Camadas do ambiente Python

```mermaid
flowchart LR
    A["Spack<br/>spack.lock"] -->|"spack install"| B["view<br/>.spack-env/view"]
    B -->|"python3 -m venv<br/>--system-site-packages"| C["venv/"]
    C -->|"spack-view.pth"| D["NumPy 1.26.4<br/>Pandas, SciPy, sklearn<br/>Matplotlib (da view)"]
    C -->|"pip install<br/>requirements.lock.txt"| E["TensorFlow 2.18.0<br/>Keras 3.6.0<br/>nvidia-*-cu12"]
    D --> F["Ambiente final"]
    E --> F
```

Por que duas camadas em vez de compilar `py-tensorflow` com Spack: o
`package.py` exige Bazel 6.5 e reconstrói o TensorFlow inteiro — horas de
compilação e uma cadeia de dependências grande. O wheel oficial do TensorFlow
já embarca CUDA 12.5 e cuDNN 9.3 empacotados como wheels `nvidia-*-cu12`, o
que dá suporte a GPU sem depender do CUDA institucional. Detalhes e trade-offs
em [`SPACK-ENVIRONMENT.md`](SPACK-ENVIRONMENT.md).

O arquivo `spack-view.pth` dentro da venv aponta para o `site-packages` da
view. Isso significa que NumPy e companhia vêm do Spack (compilados com o
OpenBLAS da árvore), e o pip não os reinstala.

## 3. Fluxo de treinamento

```mermaid
flowchart TD
    A["train.py<br/>--device cpu|gpu|auto"] --> B["utils.configure_device_env<br/>(ANTES de importar TF)"]
    B --> C["carrega configs/mnist.yaml"]
    C --> D["set_seed(1234)"]
    D --> E["resolve /CPU:0 ou /GPU:0"]
    E --> F["data.load_split(train)"]
    E --> G["data.load_split(val)"]
    F --> H["normalize: uint8→float32/255<br/>adiciona canal"]
    G --> H
    H --> I["model.build_cnn<br/>Conv→Pool→Conv→Pool→Dense"]
    I --> J["warm-up: fit(epochs=1) completo<br/>+ validation_data"]
    J --> K["fit(epochs=N) único<br/>callback mede cada época"]
    K --> L["registra loss, acc,<br/>val_loss, val_acc, tempo"]
    L --> M{"repetição < repeats?"}
    M -->|sim| O2["reconstrói modelo<br/>mesma semente"]
    O2 --> J
    M -->|não| N["agrega: mediana, s, CV"]
    N --> O["model.save + metadata.json<br/>nó, job, TF/CUDA/cuDNN, tempos"]
    O --> P["history.json + config.json"]
```

O warm-up é o ponto mais fácil de errar: sem ele, a primeira época absorve a
inicialização do runtime CUDA e qualquer comparação CPU × GPU fica inválida a
favor da CPU.

## 4. Fluxo dos três experimentos

```mermaid
flowchart TB
    subgraph A["Cenário A — partição cpu"]
        A1["bartolomeu-dias<br/>ou vasco-da-gama"] --> A2["CUDA_VISIBLE_DEVICES=''"]
        A2 --> A3["/CPU:0<br/>16 CPUs"]
    end

    subgraph B["Cenário B — partição gpu, device CPU"]
        B1["pedro-alvares-cabral"] --> B2["CUDA_VISIBLE_DEVICES=''"]
        B2 --> B3["/CPU:0<br/>8 CPUs"]
    end

    subgraph C["Cenário C — partição gpu, device GPU"]
        C1["pedro-alvares-cabral"] --> C2["--gres=gpu:1"]
        C2 --> C3["/GPU:0<br/>NVIDIA A2 16 GB"]
    end

    A3 --> D["results/cpuA-job*/"]
    B3 --> E["results/b-job*/"]
    C3 --> F["results/c-job*/"]
    D --> G["compare_results.py"]
    E --> G
    F --> G
    G --> H["COMPARISON.md<br/>speedup = T_CPU / T_GPU<br/>figuras"]
```

O cenário B existe para separar dois efeitos que costumam ser confundidos:
"a GPU é mais rápida" e "o nó GPU tem outro hardware". Comparando A × B mede-se
a diferença entre nós de CPU; B × C mede o efeito do dispositivo no **mesmo**
nó físico.

## 5. Fluxo de avaliação

```mermaid
flowchart LR
    A["results/run/model.keras"] --> B["evaluate.py"]
    C["data/mnist.npz<br/>split test"] --> D["load_split(test)"]
    D --> B
    B --> E["predict → argmax"]
    E --> F["accuracy_score"]
    E --> G["confusion_matrix"]
    E --> H["precision/recall/F1<br/>por classe"]
    F --> I["metrics.json"]
    G --> J["confusion_matrix.png"]
    H --> K["classification_report.txt"]
    E --> L["misclassified.png<br/>erros + confiança"]
```

A avaliação usa um split que não participa do treinamento **nem** da validação.
O `metadata.json` de cada execução guarda a acurácia de validação; o
`metrics.json` guarda a de teste. A diferença entre as duas é informação
diagnóstica, não ruído.

## 6. Fluxo operacional Slurm

```mermaid
sequenceDiagram
    participant U as Usuário (mgt1)
    participant FS as /home (NFS)
    participant S as slurmctld
    participant N as Nó alocado
    participant R as results/

    Note over U,FS: Etapa offline (só mgt1 tem Internet)
    U->>FS: prepare_data.py → data/mnist.npz
    U->>FS: bootstrap-venv.sh → venv/ + TensorFlow
    Note over U,S: Submissão
    U->>S: sbatch slurm/mnist_gpu.slurm
    S-->>U: job id
    S->>N: aloca nó + gres/gpu
    N->>FS: lê scripts/, venv/, data/
    N->>N: source scripts/env-common.sh
    N->>N: check_gpu.py (utilização real)
    N->>N: train.py --device gpu
    N->>R: model.keras + metadata.json
    N->>R: evaluate.py + predict.py
    N->>R: compare_results.py
    N-->>S: exit 0
    U->>R: lê COMPARISON.md
```

O nó de cálculo **não** executa `spack concretize`, `spack install`, `spack spec`
nem `pip install`: tudo isso exige rede ou escrita que o job não deve fazer. Ele
apenas lê a view já instalada.

## 7. Onde cada artefato nasce

| Artefato | Produzido em | Nó | Versionado |
|---|---|---|---|
| `spack.lock` | `spack concretize` | mgt1 | sim |
| `.spack-env/view` | `spack install` | mgt1 | não |
| `venv/` | `bootstrap-venv.sh` | mgt1 | não |
| `data/mnist.npz` | `prepare_data.py` | mgt1 | não |
| `results/<run>/*` | `train.py`, `evaluate.py` | nó de cálculo | não |
| `results/COMPARISON.md` | `compare_results.py` | nó de cálculo | não |
