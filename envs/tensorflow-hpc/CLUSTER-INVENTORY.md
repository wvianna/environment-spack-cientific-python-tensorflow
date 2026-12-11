# CLUSTER-INVENTORY — Escola de Sagres

> Inventário **somente leitura**, coletado com
> `.agents/skills/spack-hpc-environment/scripts/inspect-hpc.sh` e
> `inspect-spack.sh`, mais consultas pontuais de leitura.
> Data: 2026-12-11 14:10 BRT · Nó de coleta: `mgt1` · Usuário: `william.vianna`
> Nenhum comando de escrita, concretização ou instalação foi executado nesta fase.

## 1. Sistema

| Item | Valor | Confiança |
|---|---|---|
| Hostname | `mgt1` (login/gerenciamento) | CONFIRMADO |
| SO | Rocky Linux 8.9 (Green Obsidian) | CONFIRMADO |
| Kernel | 4.18.0-513.5.1.el8_9.x86_64 | CONFIRMADO |
| Arquitetura | x86_64 | CONFIRMADO |
| Plataforma Spack | `linux-rocky8-zen2` | CONFIRMADO |

## 2. CPU e memória

| Item | Valor |
|---|---|
| Modelo | AMD EPYC 7302 16-Core Processor |
| Sockets × cores × threads | 2 × 16 × 2 = 64 CPUs lógicas |
| Frequência | 1500–3000 MHz |
| Cache | L1d 32K, L1i 32K, L2 512K, L3 16384K por CCX |
| NUMA | 2 nós (0–15,32–47 e 16–31,48–63) |
| Flags relevantes | `avx2`, `fma`, `avx512` **ausente** |
| Memória | ~251 GiB por nó (`RealMemory=257113`) |

`avx512` não aparece em `/proc/cpuinfo`: o binário deve ser AVX2. Isso é
coerente com `target=zen` no manifesto.

## 3. GPU

| Item | Valor | Confiança |
|---|---|---|
| Nó | `pedro-alvares-cabral` (partição `gpu`) | CONFIRMADO |
| Modelo | NVIDIA A2 | CONFIRMADO |
| Quantidade | 2 (`Gres=gpu:2`) | CONFIRMADO |
| Compute capability | 8.6 (Ampere) | CONFIRMADO na documentação; confirmar com `nvidia-smi` no nó |
| Memória por GPU | 16 GB (16384 MiB) | CONFIRMADO |
| Driver | não consultável de `mgt1` (sem dispositivo); registrar no job | **NÃO VERIFICADO** |
| `nvidia-smi` em `mgt1` | falha (esperado — sem driver/GPU) | CONFIRMADO |

## 4. Scheduler

| Item | Valor |
|---|---|
| Slurm | 23.11.8 |
| Partição `cpu` | nós `bartolomeu-dias`, `vasco-da-gama`; 128 CPUs; `Default=YES`; `MaxTime=UNLIMITED` |
| Partição `gpu` | nó `pedro-alvares-cabral`; 64 CPUs; `gres/gpu=2`; `TRESBillingWeights` GRES/gpu=20.0 |
| `DefMemPerCPU` | 4000 MB em ambas |
| Política de oversubscribe | `OverSubscribe=NO` |

Os nomes de partição e de nó do memorial foram **confirmados** no ambiente real,
não presumidos.

## 5. Spack

| Item | Valor |
|---|---|
| Versão | 0.23.1 |
| `spack_root` | `/opt/software/spack` (institucional, somente leitura) |
| Repositórios | `builtin` → `/opt/software/spack/var/spack/repos/builtin` |
| Python do Spack | 3.8.17 |
| Árvore de instalação | `/home/william.vianna/spack` (configuração do usuário) |
| `build_jobs` | 8 |
| `source_cache` | `/home/william.vianna/.spack/source_cache` |
| Compiladores | `gcc@8.5.0` (único) |
| Ambientes registrados | nenhum antes desta sessão |
| Build cache | nenhum configurado |
| Tamanho atual da árvore | 38 GB |

### Pacotes relevantes já instalados na árvore

| Pacote | Versões |
|---|---|
| `python` | 3.11.7 (`+shared`) |
| `py-numpy` | 1.26.4 (2 builds) |
| `py-pandas` | 2.2.3 |
| `py-scikit-learn` | 1.5.2 (2 builds) |
| `py-matplotlib` | 3.8.4 (`backend=agg`) |
| `py-pyyaml` | 6.0 |
| `cuda` | 11.8.0 |
| `cudnn` | 8.8.1.3-11, 8.9.7.29-11 |
| `cutensor` | 2.0.1.2 |
| `cmake` | 3.27.9 |
| `py-tensorflow` | **não instalado** (`spack find` retorna vazio) |

## 6. CUDA institucional

| Item | Valor |
|---|---|
| `/usr/local/cuda` | symlink → `cuda-12.9` |
| Uso neste projeto | **nenhum** — o wheel do TensorFlow traz CUDA 12.5 próprio |
| Motivo de não usar | evitar dependência de `LD_LIBRARY_PATH` institucional e de mudanças de driver |

## 7. Armazenamento e rede

| Item | Valor |
|---|---|
| `/home` | NFS 4.2, `mgt1-ice1-1:/export/home`, 77 TB, 20 TB usados, **57 TB livres** |
| `/opt/software` | NFS 4.2, `mgt1-ice1-1:/export/software` |
| `/` | local, 100 GB, 66 GB usados, 35 GB livres |
| `/tmp` | mesmo `/` local |

### Acesso à Internet — restrição crítica

| Nó | Rota externa aferida |
|---|---|
| `mgt1` | **sim** — `https://pypi.org` HTTP 200, `https://storage.googleapis.com` HTTP 200 |
| `bartolomeu-dias` | **não** (informado pelo usuário) |
| `vasco-da-gama` | **não** (informado pelo usuário) |
| `pedro-alvares-cabral` | **não** (informado pelo usuário) |

Consequência imposta ao projeto: **todo download ocorre em `mgt1`, antes do
Slurm**. Implementado por guarda explícita em `scripts/prepare_data.py` e
`scripts/bootstrap-venv.sh`, ambos abortando quando detectam `SLURM_JOB_ID`.

## 8. Fila no momento do diagnóstico

Jobs de terceiros ocupavam ambos os nós de CPU e as 2 GPUs do nó GPU
(`AllocTRES=cpu=46,mem=147G,gres/gpu=2`). Implicação: qualquer job submetido
espera; os tempos medidos precisam registrar o contexto de contenção.

## 9. Itens não verificados

| Item | Por que | Como verificar |
|---|---|---|
| Driver NVIDIA e versão exata | `mgt1` não tem dispositivo GPU | `nvidia-smi` dentro de `slurm/check_gpu.slurm` |
| Compute capability efetiva | idem | `nvidia-smi --query-gpu=compute_cap` |
| Contenção de rede nos nós | não instrumentado | fora de escopo |
| Cotas de disco por usuário | `df` não mostra cota | `quota -s` (não executado) |

Nenhum item desta seção foi usado como premissa de instalação.
