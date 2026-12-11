# PROJECT-STATUS — tensorflow-hpc

> Modelo de três estados da skill `spack-hpc-environment`.
> Atualizado: 2026-12-11 14:45 BRT.

## 1. Escopo

**Dentro do escopo:** criar ambiente Spack isolado com Python científico e
TensorFlow; estudo de caso MNIST; comparação CPU × GPU; jobs Slurm; documentação.

**Fora do escopo:** alterar `/opt/software/spack`, drivers NVIDIA, CUDA
institucional, configuração do Slurm, NFS, contas de terceiros; `sudo`.

## 2. Desired State

| Dimensão | Requisito |
|---|---|
| Objetivo | IA/ML didático — classificação de dígitos |
| Linguagem | Python 3.11 |
| Bibliotecas | TensorFlow 2.x, NumPy, Pandas, Matplotlib, Scikit-learn |
| Paralelismo | CPU multithread + CUDA (GPU única) |
| Escala | 1 nó, 1 tarefa, partições `cpu` e `gpu` |
| Reprodutibilidade | `spack.yaml` + `spack.lock` + `requirements.lock.txt`, usado por time e agentes |
| Restrições | nós de cálculo sem Internet; sem escrita institucional; aprovação por gate |

## 3. Observed State

Resumo (detalhe em [`CLUSTER-INVENTORY.md`](CLUSTER-INVENTORY.md)):

- Rocky Linux 8.9, x86_64, AMD EPYC 7302 (64 CPUs, AVX2, sem AVX-512), 251 GiB;
- 1 nó GPU `pedro-alvares-cabral` com 2 × NVIDIA A2 (8.6, 16 GB);
- Slurm 23.11.8, partições `cpu` e `gpu`;
- Spack 0.23.1 institucional em `/opt/software/spack`, árvore gravável
  `~/spack` com 38 GB;
- `gcc@8.5.0` único compilador; plataforma `linux-rocky8-zen2`;
- Python 3.11.7, NumPy 1.26.4, Pandas 2.2.3, sklearn 1.5.2, Matplotlib 3.8.4
  já instalados;
- `py-tensorflow` **não** instalado;
- CUDA institucional 12.9 em `/usr/local/cuda`;
- Internet **somente** em `mgt1`.

## 4. Reconciliação

| Categoria | Pacotes | Ação |
|---|---|---|
| Já instalado na árvore `~/spack` | `python@3.11.7`, `py-numpy@1.26.4`, `py-pandas@2.2.3`, `py-scikit-learn@1.5.2`, `py-matplotlib@3.8.4`, `py-pyyaml@6.0` + transitivas | **reutilizar** |
| A compilar | nenhum | — |
| Externo institucional | nenhum declarado no manifesto | — |
| Fora do Spack (ADR-001) | TensorFlow 2.18.0 + 45 dependências | venv sobre a view, wheel oficial |

`spack install` foi no-op: todas as raízes e dependências já existiam. Nenhuma
compilação nova, nenhuma escrita em `/opt/software/spack`.

## 5. Arquitetura escolhida

```text
Spack (base científica, spack.lock)
   └── view .spack-env/view  (Python 3.11.7, NumPy/BLAS, Pandas, sklearn, Matplotlib)
         └── venv/  (--system-site-packages + spack-view.pth)
               └── TensorFlow 2.18.0 + Keras 3.6.0 + nvidia-*-cu12 (CUDA 12.5)
```

## 6. ADRs

### ADR-001 — TensorFlow via wheel oficial, não `py-tensorflow` do Spack

- **Contexto:** `py-tensorflow` exige `bazel@6.5.0` e reconstrói o framework;
  build de horas no nó de login, com `gcc@8.5.0`, risco alto de falha.
- **Decisão:** Spack provê a base científica; TensorFlow vem do wheel
  `tensorflow[and-cuda]`, que embarca CUDA 12.5 e cuDNN 9 como wheels.
- **Consequências:** TensorFlow não está no `spack.lock`; reprodutibilidade
  garantida por `requirements.lock.txt`. Não depende do CUDA institucional 12.9.
- **Alternativas rejeitadas:** compilar com Spack (inviável no login); pip sobre
  o Python do sistema (não reproduzível); Conda (segundo gerenciador).

### ADR-002 — `target=zen`

- **Contexto:** o gcc 8.5.0 não aceita `znver2`; a árvore existente usa
  `linux-rocky8-zen`.
- **Decisão:** `packages: all: target: [zen]`.
- **Consequência:** reutiliza as instalações existentes; não aproveita AVX-512
  (ausente no EPYC 7302 de qualquer forma).

### ADR-003 — Dataset preparado apenas em `mgt1`

- **Contexto:** somente `mgt1` tem Internet.
- **Decisão:** `prepare_data.py` baixa e reorganiza os splits no login; aborta
  dentro de alocação Slurm; `data/mnist.npz` fica em `/home` (NFS).
- **Consequência:** jobs nunca dependem de rede; falham rápido (`exit 4`) se o
  arquivo não existir.

### ADR-004 — `keras==3.6.0`

- **Contexto:** Keras 3.16 usa `np.array(copy=None)`, exigido NumPy ≥ 2; a view
  fornece 1.26.4 e trocá-lo quebraria SciPy/sklearn do Spack.
- **Decisão:** fixar Keras 3.6.0.
- **Consequência:** `model.save()`/`load_model()` funcionam com NumPy 1.26.4;
  verificado por teste automatizado.

### ADR-005 — Cenário B (CPU no nó GPU)

- **Contexto:** comparar A × C mistura dispositivo e hardware do nó.
- **Decisão:** executar o mesmo script no nó GPU com `TF_DEVICE=cpu`, mantendo
  `--gres=gpu:1` para garantir o mesmo nó e o mesmo tipo de recurso.
- **Consequência:** `T_B / T_C` isola o efeito do dispositivo.

## 7. Riscos

| ID | Risco | Impacto | Mitigação |
|---|---|---|---|
| R1 | Nó GPU com 1 nó só e 2 GPUs ocupadas | jobs esperam dias | jobs deixados na fila; documentado em `RESULTS.md` |
| R2 | Nós compartilhados | variância nos tempos | registrar `slurm-context.txt`; não reportar diferenças pequenas |
| R3 | Cenário A com 16 CPUs vs B/C com 8 | favorece CPU na comparação A×C | conclusão principal usa B×C |
| R4 | Driver NVIDIA desconhecido | wheel pode exigir driver ≥ 525 | `check_gpu.slurm` verifica antes |
| R5 | Wheel não entra no `spack.lock` | reprodutibilidade parcial | `requirements.lock.txt` + ADR-001 |
| R6 | Sem replicas | sem intervalo de confiança | limitação declarada em `EXPERIMENTS.md` |

## 8. Estado por requisito

| ID | Requisito | Status |
|---|---|---|
| R-001 | Ambiente Spack isolado reproduzível | `CONCLUÍDO` |
| R-002 | TensorFlow funcional | `CONCLUÍDO` |
| R-003 | Suporte GPU | `CONCLUÍDO` — `PASS`, 92% de utilização |
| R-004 | Estudo de caso MNIST (dados/modelo/treino) | `CONCLUÍDO` |
| R-005 | Avaliação independente | `CONCLUÍDO` (smoke) |
| R-006 | Inferência | `CONCLUÍDO` (smoke) |
| R-007 | Três cenários CPU × GPU | `CONCLUÍDO` | 27272/27273/27274, 3 repetições |
| R-008 | Jobs Slurm funcionais | `CONCLUÍDO` | `ExitCode 0:0` nos três |
| R-009 | Documentação + Mermaid | `CONCLUÍDO` | `docs/` |
| R-010 | Relatório comparativo | `CONCLUÍDO` | 4,12× (IC95 4,08–4,17) |

## 9. Aprovações

Registradas em [`INSTALLATION-LOG.md`](INSTALLATION-LOG.md), seção "Gates".
