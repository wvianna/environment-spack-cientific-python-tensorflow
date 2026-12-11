# Ambiente Spack e decisão TensorFlow

## 1. Inventário que sustentou a decisão

Leitura somente leitura, em `mgt1`, 2026-12-11.

| Item | Valor observado | Fonte |
|---|---|---|
| SO | Rocky Linux 8.9 (Green Obsidian), kernel 4.18.0-513.5.1.el8_9 | `/etc/os-release` |
| Arquitetura | `x86_64`, plataforma Spack `linux-rocky8-zen2` | `spack arch` |
| CPU | AMD EPYC 7302 16-Core, 2 sockets × 16 cores × 2 threads = 64 CPUs lógicas | `lscpu` |
| Memória | ~251 GiB por nó | `free -h` |
| GPU | 2 × NVIDIA A2, compute capability 8.6, 16 GB cada, no nó `pedro-alvares-cabral` | `scontrol show node` / `nvidia-smi` no nó GPU |
| Slurm | 23.11.8; partições `cpu` (2 nós) e `gpu` (1 nó, `gres/gpu=2`) | `sinfo`, `scontrol` |
| Spack | 0.23.1 em `/opt/software/spack` (institucional, somente leitura) | `spack --version` |
| Árvore gravável | `/home/william.vianna/spack` (38 GB, 217+ specs) | `spack config get config` |
| Compilador | `gcc@8.5.0` (único registrado) | `spack compiler list` |
| Externos detectáveis | inclui `cuda`, `bazel`, `cmake`, `python` | `spack external list` |
| CUDA institucional | `/usr/local/cuda` → `cuda-12.9` | `ls -d /usr/local/cuda*` |
| CUDA na árvore Spack | `cuda@11.8.0`, `cudnn@8.8.1.3-11`, `cudnn@8.9.7.29-11` | `spack find` |
| Rede | `mgt1` tem Internet (pypi, storage.googleapis.com HTTP 200); nós de cálculo **não** | `curl -sSI` |
| `/home` | NFS 4.2, `mgt1-ice1-1:/export/home`, 77 TB, 57 TB livres | `findmnt` |

## 2. Desired State

Executar uma CNN didática no MNIST, comparando CPU e GPU, com:

- Python científico (NumPy, Pandas, Matplotlib, Scikit-learn);
- TensorFlow funcional em CPU **e** GPU NVIDIA;
- ambiente reproduzível por arquivo (`spack.yaml` + `spack.lock`);
- execução em nós de cálculo via Slurm, sem depender de Internet nos nós.

## 3. Reconciliação — por que não compilar `py-tensorflow`

A skill manda seguir a ordem: reutilizar Spack existente → declarar externo →
build cache → compilar. Para o TensorFlow, a ordem foi aplicada e o resultado
foi diferente do habitual.

### 3.1 O que o `package.py` exige (CONFIRMADO)

`/opt/software/spack/var/spack/repos/builtin/packages/py-tensorflow/package.py`:

| Restrição | Valor |
|---|---|
| Build system | `generic` com `PythonPipBuilder`, mas o build real roda Bazel |
| Bazel | `bazel@6.5.0` para `@2.16:` |
| Python | `python@3.9:3.12` para `@2.16:` |
| CUDA | dependência `cuda` com `cuda_arch` |
| Compilação | reconstrói o TensorFlow completo a partir do código-fonte |

Consequência: compilar `py-tensorflow@2.18.0` significaria compilar Bazel
(que por sua vez puxa uma cadeia Java), depois horas de build do TensorFlow no
nó de login, num `gcc@8.5.0` antigo, com risco alto de falha de build. Isso
viola duas regras da skill: "reutilizar antes de compilar" e "não executar
compilação pesada no nó de gerenciamento".

### 3.2 O que o wheel oficial oferece (CONFIRMADO)

`pip install "tensorflow[and-cuda]==2.18.0"` instala, entre outros:

```
tensorflow==2.18.0        keras==3.6.0
nvidia-cublas-cu12==12.5.3.2      nvidia-cudnn-cu12==9.3.0.75
nvidia-cuda-cupti-cu12==12.5.82   nvidia-cufft-cu12==11.2.3.61
nvidia-cuda-nvcc-cu12==12.5.82    nvidia-curand-cu12==10.3.6.82
nvidia-cuda-nvrtc-cu12==12.5.82   nvidia-cusolver-cu12==11.6.3.83
nvidia-cuda-runtime-cu12==12.5.82 nvidia-cusparse-cu12==12.5.1.3
nvidia-nccl-cu12==2.21.5          nvidia-nvjitlink-cu12==12.5.82
```

O wheel é compilado com CUDA 12.5 (`tf.sysconfig.get_build_info()` reporta
`cuda_version=12.5.1`, `cudnn_version=9`, `is_cuda_build=True`) e traz as
bibliotecas CUDA como pacotes Python — não depende do CUDA institucional nem
de `LD_LIBRARY_PATH` do sistema. O driver instalado nos nós GPU é suficiente
(qualquer driver ≥ 525 atende CUDA 12.5 em modo de compatibilidade).

### 3.3 Decisão (ADR-001)

**Spack provê a base científica; o TensorFlow vem do wheel oficial em uma venv
empilhada sobre a view.**

| Alternativa | Veredito |
|---|---|
| `py-tensorflow` do Spack | rejeitada: Bazel + horas de build no login, alto risco |
| TensorFlow via `pip` sobre o Python do sistema | rejeitada: o Python do sistema não é gerenciado nem reproduzível |
| TensorFlow via `pip` sobre a view do Spack | **adotada**: base científica versionada + wheel oficial com CUDA empacotado |
| Conda/`micromamba` | rejeitada: cria um segundo gerenciador concorrente com o Spack |

Custo aceito: o TensorFlow não entra no `spack.lock`. A reprodutibilidade dele
é garantida por `requirements.lock.txt` (versões exatas de 45 pacotes) e pelo
`spack.lock` (base científica). Os dois arquivos juntos fixam o ambiente.

## 4. Manifesto

`spack.yaml`:

```yaml
spack:
  specs:
  - python@3.11.7 +shared
  - py-numpy@1.26.4
  - py-pandas@2.2.3
  - py-matplotlib@3.8.4 backend=agg
  - py-scikit-learn@1.5.2
  - py-pyyaml@6.0
  view: true
  concretizer:
    unify: true
  packages:
    all:
      target: [zen]
```

Escolhas e o motivo de cada uma:

| Escolha | Motivo |
|---|---|
| `python@3.11.7` | já instalado na árvore; faixa exigida por TF 2.18 é `3.9:3.12` |
| `target: zen` | reutiliza as instalações existentes em `linux-rocky8-zen`; `znver2` é rejeitado pelo gcc 8.5.0 |
| `py-matplotlib backend=agg` | nó sem display; backend `agg` evita falha ao gerar figuras |
| `py-pyyaml@6.0` | já instalado; usado para ler `configs/mnist.yaml` |
| `unify: true` | uma única configuração por dependência — comparabilidade |
| Sem `install_tree` explícito | herda `~/spack` da configuração do usuário |

Reconciliação efetiva: **as 6 raízes e todas as dependências já existiam na
árvore**. O `spack install` não compilou nada — apenas ligou a view. Nenhuma
escrita em `/opt/software/spack`.

## 5. Camada venv

`scripts/bootstrap-venv.sh`:

1. exige a view instalada;
2. `python3 -m venv --system-site-packages venv`;
3. grava `venv/lib/python3.11/site-packages/spack-view.pth` com o caminho do
   `site-packages` da view — é isso que faz NumPy/Pandas/etc. virem do Spack;
4. `pip install -r requirements.lock.txt`.

**Só roda em `mgt1`**: o script detecta `SLURM_JOB_ID` e aborta, porque
`pip install` exige Internet.

Keras foi fixado em **3.6.0**: a versão 3.16.0 (instalada por padrão pelo
TensorFlow 2.18) exige NumPy ≥ 2 para `model.save()`, mas a view do Spack
fornece NumPy 1.26.4. O sintoma era:

```
ValueError: NoneType copy mode not allowed
  keras/src/backend/common/variables.py:460
```

Fixar Keras preserva o NumPy do Spack (que é o que garante o BLAS/OpenMP da
árvore) em vez de trocar o NumPy e quebrar SciPy/sklearn compilados.

## 6. Ativação em jobs

`scripts/env-common.sh` (carregado com `source`):

1. ativa o ambiente Spack, se `spack` estiver no `PATH` (silencioso se não);
2. coloca `venv/bin` à frente no `PATH` — a view também tem `python3`, e ele
   **não** enxerga o TensorFlow;
3. exporta `LD_LIBRARY_PATH` com todos os `nvidia/*/lib` da venv;
4. fixa `OMP_NUM_THREADS`, `TF_NUM_INTRAOP_THREADS`, `TF_NUM_INTEROP_THREADS`,
   `TF_CPP_MIN_LOG_LEVEL`.

Em shell não interativo, `source` do `setup-env.sh` do Spack é obrigatório;
o script trata isso e não falha se o Spack não estiver carregado.

## 7. Reproduzir em outro lugar

```bash
cd envs/tensorflow-hpc
spack -e . concretize          # ou reuse o spack.lock existente
spack -e . install
bash scripts/bootstrap-venv.sh
python scripts/prepare_data.py --data-dir data
python -m pytest tests -q
```

Observações de portabilidade:

- `target: zen` assume AVX2. Em cluster com CPU mais nova, o `spack.lock`
  ainda funciona (binários AVX2 rodam em CPUs posteriores), mas não aproveita
  AVX-512.
- O `spack.lock` amarra hashes a `linux-rocky8-zen` + `gcc@8.5.0`. Em outro SO
  ou compilador, reconcretize.
- Se o outro cluster tiver CUDA institucional com driver antigo, o wheel
  `and-cuda` pode exigir driver ≥ 525. Verifique com `nvidia-smi`.
- `data/mnist.npz` não viaja com o repositório; regenere no nó com Internet.

## 8. O que foi gravado onde

| Caminho | Conteúdo | Alterado por |
|---|---|---|
| `envs/tensorflow-hpc/spack.lock` | 6 raízes, dezenas de dependências | `spack concretize` |
| `envs/tensorflow-hpc/.spack-env/view` | links para a árvore | `spack install` |
| `envs/tensorflow-hpc/venv` | TensorFlow + CUDA wheels | `bootstrap-venv.sh` |
| `~/spack/linux-rocky8-zen/` | prefixos das instalações | nenhum novo nesta sessão |
| `/opt/software/spack` | — | **nenhuma escrita** |
