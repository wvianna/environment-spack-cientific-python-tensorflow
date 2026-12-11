# environment-spack-cientific-python-tensorflow

O projeto visa criar um ambiente SPACK para computação científica em Python com suporte a TensorFlow, utilizando a skill `spack-hpc-environment`, incluindo um estudo de caso didático para treinamento e validação de modelos de aprendizado de máquina.

Coleção de **skills para agentes de IA** (GitHub Copilot, Claude Code e compatíveis com o formato `SKILL.md`). Cada skill empacota instruções, regras, templates e scripts para que o agente execute uma tarefa especializada com consistência.

Repositório: <https://github.com/wvianna/skills-agents>

## Estrutura

```
.github/skills/   # skills consumidas pelo GitHub Copilot (VS Code / GitHub)
.agents/skills/   # skills consumidas por agentes que leem .agents/skills
envs/             # ambientes construídos aplicando as skills
  tensorflow-hpc/ #   Python + TensorFlow (CPU/GPU) + estudo de caso MNIST
  sci-python/     #   documentação histórica do ambiente científico anterior
docs/             # memoriais de criação e relatórios de implementação
images/           # imagens usadas na documentação
```

Cada skill é uma pasta com `SKILL.md` (frontmatter YAML com `name` e `description`) e, quando necessário, subpastas `references/`, `rules/`, `templates/`, `workflows/`, `scripts/` e `profiles/` carregadas sob demanda.

Cada ambiente em `envs/` é autocontido: traz manifesto e lock, instruções de
ativação, jobs Slurm, documentação e os registros de validação da skill.

### Por que duas pastas?

O formato do conteúdo é o mesmo; muda apenas **onde cada cliente procura** a skill.

- **`.github/`** — pasta de convenção do ecossistema GitHub/Copilot. O VS Code descobre skills em `.github/skills/`, e a mesma pasta abriga as outras customizações do Copilot (`.github/prompts/`, `.github/instructions/`, `.github/agents/`, `.github/workflows/`).
- **`.agents/`** — convenção neutra de fornecedor, adotada por agentes que seguem o formato aberto de skills (Claude Code e similares). Não depende do GitHub.

| | `.github/skills/` | `.agents/skills/` |
|---|---|---|
| Quem lê | Copilot / VS Code | agentes genéricos (Claude Code etc.) |
| Formato | `SKILL.md` + frontmatter | idêntico |
| Outros usos da pasta | prompts, instructions, agents, workflows | só skills |

Consequência: uma skill em `.github/skills/` não é vista automaticamente por um agente que só olha `.agents/skills/`, e vice-versa. Para compartilhar, duplique a pasta ou crie um symlink.

## Skills disponíveis

### `.github/skills/`

| Skill | Para que serve |
|---|---|
| `sdd-software` | Especificar e implementar software (web, backend, APIs, serviços, apps) com Spec-Driven Development adaptativo; cobre features, endpoints, regras de negócio, schema, bugs e refatorações. |
| `artigo-cientifico-latex` | Produzir, revisar e compilar artigos científicos em LaTeX (BibTeX/BibLaTeX), com rigor metodológico e referências verificáveis. |
| `monografia-engenharia-latex` | Produzir e revisar monografias de Engenharia: ABNT, evidências verificáveis, diagramas Mermaid e projeto LaTeX compilável para PDF. |
| `ai-prompt-engineering-safety-review` | Revisar prompts quanto a segurança, viés, vulnerabilidades e eficácia, com recomendações e metodologia de teste. |

### `.agents/skills/`

| Skill | Para que serve |
|---|---|
| `spack-hpc-environment` | Planejar, construir, validar e documentar ambientes Spack reprodutíveis em clusters HPC (Slurm, CUDA, MPI, BLAS, build cache, handoff). |
| `convert-documents-to-markdown` | Converter Word, PowerPoint, Excel, OpenDocument, RTF, EPUB, CSV e PDF para Markdown (GFM). |
| `slurm-job-assistant` | Planejar, preparar, validar e documentar jobs HPC no Slurm: sbatch, GPU, MPI/OpenMP, arrays, diagnóstico e reprodutibilidade. |

## Como usar

**Em um projeto:** copie (ou crie um symlink de) a pasta da skill para uma destas localizações:

```
<projeto>/.github/skills/<nome-da-skill>/   # Copilot
<projeto>/.agents/skills/<nome-da-skill>/   # agentes que leem .agents/
```

**Nível de usuário** (disponível em todos os projetos):

```
~/.copilot/skills/<nome-da-skill>/
~/.agents/skills/<nome-da-skill>/
~/.claude/skills/<nome-da-skill>/
```

O agente seleciona a skill pela `description` do frontmatter — descrições devem listar os gatilhos (palavras e situações) em que a skill deve ser acionada.

## Ambiente anterior: computação científica em Python (`envs/sci-python`)

> **Documentação histórica.** A pasta `envs/sci-python/` não faz parte desta
> árvore de trabalho. O conteúdo abaixo é preservado como registro do método da
> skill, não como ambiente instalado. O ambiente verificável deste repositório é
> [`envs/tensorflow-hpc/`](envs/tensorflow-hpc/).

Ambiente SPACK para computação científica python criado com a skill
`spack-hpc-environment` (Desired State → inventário → reconciliação → instalação →
validação → handoff).

Cluster Escola de Sagres, nó de login `mgt1`. As seções abaixo seguem a ordem do ciclo,
e cada afirmação tem evidência anexada na pasta.

### 1. Desired State — conteúdo declarado (16 raízes, 217 specs)

| Raiz | Versão | Variante relevante |
|---|---|---|
| `python` | 3.11.7 | +shared |
| `openblas` | 0.3.26 | `threads=openmp` |
| `openmpi` | 5.0.3 | — |
| `hdf5` | 1.14.5 | `+hl +mpi` |
| `py-numpy` | 1.26.4 | `^openblas threads=openmp` |
| `py-scipy` | 1.13.1 | `^openblas threads=openmp` |
| `py-matplotlib` | 3.8.4 | `^openblas threads=openmp` |
| `py-scikit-learn` | 1.5.2 | `^openblas threads=openmp` |
| `py-sympy` | 1.13.0 | — |
| `py-pandas` | 2.2.3 | — |
| `py-h5py` | 3.12.1 | `+mpi` |
| `py-mpi4py` | 3.1.5 | — |
| `py-jupyterlab` | 4.0.1 | — |
| `py-ipykernel` | 6.23.1 | — |
| `py-jsonschema` | 4.17.3 | fixado para evitar a cadeia Rust |
| `py-cupy` | 13.1.0 | `+cuda cuda_arch=86` |

Dependências puxadas automaticamente: `cudnn@8.8.1.3-11` e `cutensor@2.0.1.2` (binários NVIDIA), `cuda@11.8.0` e `nccl@2.22.3` reutilizados da árvore.

### 2. Inventário (Observed State) — contexto de infraestrutura

| Item | Valor |
|---|---|
| Nó de trabalho | `mgt1` (login/gerenciamento) |
| SO / arquitetura | Rocky Linux 8.9, x86_64 |
| CPU | AMD EPYC 7302, 64 CPUs lógicas, 2 NUMA, ~251 GiB |
| GPU | 2 × NVIDIA A2 (compute capability 8.6), nó `pedro-alvares-cabral` |
| Scheduler | Slurm 23.11.8 — partições `cpu` e `gpu` |
| Spack | 0.23.1 em `/opt/software/spack` (institucional, somente leitura) |
| Árvore gravável | `/home/william.vianna/spack` — 38 GB após a instalação |
| Compilador | `gcc@8.5.0` (único registrado) |
| Alvo | `target=zen` (AVX2) — o gcc 8.5 não aceita `znver2` |

### 3. Reconciliação — reuso versus compilação

Reconciliação aplicada na ordem da skill — reutilizar, externo, build cache, compilar o mínimo:

| Categoria | Quantidade | Exemplos |
|---|---|---|
| Já existiam na árvore `~/spack` | 178 de 217 | python, openmpi, cuda, nccl, e a maior parte das dependências Python |
| Compiladas nesta sessão | 36 | numpy, scipy, scikit-learn, matplotlib (por causa do BLAS OpenMP), `hdf5+hl`, pandas, h5py, jupyterlab, cupy |
| Externas | 3 | `node-js@18.18.2` e `npm@9.8.1` declarados no manifesto (`prefix: /usr`); `glibc@2.28` detectada automaticamente |

Medido por `mtimes` dos prefixos: 36 + 178 + 3 = 217 specs do lock.

Decisões que evitaram retrabalho:

- `target=zen` preservou 34 GB de instalações já existentes (`linux-rocky8-zen`).
- CUDA 11.8.0 da árvore foi preferido ao externo institucional 12.4.1, por já casar com cuDNN/NCCL e não exigir download novo.
- Node.js e npm do sistema foram declarados externos, eliminando a compilação do Node que o JupyterLab 4 arrastaria.
- `py-jsonschema@4.17.3` foi fixado para cortar a cadeia `py-maturin` → `py-rpds-py` (Rust).

### 4. Instalação

```bash
spack -e envs/sci-python concretize                      # login, gera o lock
spack -e envs/sci-python install --only-concrete         # login, nunca em nó de cálculo
```

- Executada no nó de login `mgt1`, na árvore gravável `~/spack`.
- 217/217 specs instaladas, 0 erros; 36 compiladas nesta sessão.
- View em `envs/sci-python/.spack-env/view`: 362 binários, 391 headers, 387 libs.
- Duração: duas execuções — a primeira foi interrompida ao perder o terminal e a segunda
  retomou sem recompilar o que já existia.
- Log: `logs/install-2026-12-11.log`. Nada foi escrito em `/opt/software/spack`.

### 5. Validação executada

| Escopo | Resultado | Evidência |
|---|---|---|
| Login (ativação, view, BLAS, OpenMP, imports, HDF5, JupyterLab) | 10 aprovados, 0 reprovados | `logs/validate-login.log` |
| MPI 2 ranks (job `27243`, `vasco-da-gama`) | `size=2`, `allreduce=3` | `logs/slurm-cpu-27243.out` |
| BLAS 1 → 4 threads | 0,0403 s → 0,0197 s (**2,05×**) | mesmo log |
| cuPy em GPU (job `27238`) | **pendente** — nó com `gres/gpu=2` alocado por terceiros | — |

Total: 12 aprovados, 0 reprovados, 2 pendentes. Nenhum `PASS` foi registrado sem log.

### 6. Uso — ativação, jobs e reprodutibilidade

```bash
# ativação interativa
source "$(spack location -r)/share/spack/setup-env.sh"
spack env activate -d envs/sci-python

# em jobs: carrega a view sem chamar `spack spec` (proibido em nó de cálculo)
source envs/sci-python/scripts/env-common.sh
```

Validação em Slurm:

```bash
sbatch envs/sci-python/jobs/validate-cpu.sbatch   # MPI + BLAS
sbatch envs/sci-python/jobs/validate-gpu.sbatch   # cuPy
```

**Atenção — MPI:** use `mpirun -np N` dentro da alocação, não `srun`. O `openmpi@5.0.3` deste ambiente é `~internal-pmix` com `schedulers=none`, e o `srun` do cluster usa `--mpi=none`, o que abre N singletons (`size=1`). Forçar `--mpi=pmix_v5` trava o step até o time limit. MPI multi-nó não é suportado por este build.

Reprodutibilidade (R3): `spack.yaml` e `spack.lock` versionados; a view é descartável.
Em outro cluster, remova os externos `node-js`/`npm` do manifesto e reconcretize.

### 7. Handoff — conteúdo da pasta

| Arquivo | Papel |
|---|---|
| `spack.yaml` | intenção declarativa: specs, variantes, externos, view |
| `spack.lock` | decisão concretizada — reprodutibilidade |
| `CLUSTER-INVENTORY.md` | estado observado da infraestrutura, com nível de confiança |
| `PROJECT-STATUS.md` | Desired/Observed State, reconciliação, ADRs e riscos |
| `INSTALLATION-LOG.md` | comandos, gates A1–A5, erros e soluções, desvios |
| `VALIDATION-REPORT.md` | testes, critérios, evidências e limitações |
| `HANDOFF.md` | continuidade entre agentes e sessões |
| `scripts/env-common.sh` | carrega a view em shells e jobs |
| `jobs/*.sbatch` | validação CPU (MPI/BLAS) e GPU (cuPy) |

### Limitações registradas

- Alvo `zen` (AVX2): binários não são portáveis para CPUs sem AVX2 nem para arquiteturas diferentes.
- `node-js`/`npm` são externos do sistema; em outro cluster é preciso removê-los e reconcretizar.
- cuPy validado apenas em import e linkagem até a liberação do nó GPU.
- Desempenho medido em nó compartilhado: números indicativos, não janela controlada.

Documentação completa, com o raciocínio de cada decisão, em `envs/sci-python/`
(quando o diretório estiver presente).

## Ambiente TensorFlow no HPC (`envs/tensorflow-hpc`)

Ambiente verificável deste repositório: Python científico via Spack **mais**
TensorFlow 2.18 com suporte a GPU, e um estudo de caso completo de classificação
de dígitos no MNIST com comparação controlada CPU × GPU.

Cluster Escola de Sagres. O produto é o ambiente declarado (`spack.yaml` +
`spack.lock` + `requirements.lock.txt`), os registros de validação e o handoff.

| Item | Situação |
|---|---|
| Ambiente Spack (`python@3.11.7`, `py-numpy`, `py-pandas`, `py-matplotlib`, `py-scikit-learn`, `py-pyyaml`) | `CONCLUÍDO` — todas as specs já existiam na árvore; `install` não compilou nada |
| TensorFlow 2.18.0 + Keras 3.6.0 + CUDA 12.5 empacotado | `CONCLUÍDO` — venv sobre a view |
| Dataset MNIST preparado no nó de login | `CONCLUÍDO` — 50 000 / 10 000 / 10 000, SHA-256 verificado |
| Treino, avaliação e inferência em CPU | `CONCLUÍDO` — 31 testes + jobs reais |
| Uso efetivo da GPU NVIDIA A2 | `CONCLUÍDO` — `PASS`, 92% de utilização |
| Comparação CPU × GPU com estatística | `CONCLUÍDO` — **4,12× (IC95 4,08–4,17)** |

### Decisão de arquitetura (ADR-001)

O TensorFlow **não** é compilado pelo Spack: o `py-tensorflow@2.18.0` exige
Bazel 6.5 e reconstrói o framework inteiro, inviável no nó de login com
gcc 8.5.0. O wheel oficial `tensorflow[and-cuda]` já embarca CUDA 12.5 e cuDNN 9
como pacotes `nvidia-*-cu12`, sem depender do CUDA institucional 12.9.

```text
Spack (spack.lock) → view (.spack-env/view) → venv/ → tensorflow 2.18.0
                       Python, NumPy, Pandas,     Keras 3.6.0
                       SciPy, sklearn,            nvidia-*-cu12
                       Matplotlib
```

Reprodutibilidade vem dos dois arquivos juntos: `spack.lock` (base científica e
hashing) e `requirements.lock.txt` (45 versões pip exatas).

### Restrição de rede deste cluster

> **Somente `mgt1` (nó de gerenciamento) tem acesso à Internet.**
> `bartolomeu-dias`, `vasco-da-gama` e `pedro-alvares-cabral` não têm.

Todo download — dataset e criação da venv — acontece em `mgt1`, antes do Slurm.
O projeto implementa guardas explícitas: `prepare_data.py` e
`bootstrap-venv.sh` recusam-se a rodar dentro de uma alocação Slurm, e os jobs
falham com `exit 4` se `data/mnist.npz` não existir, sem tentar baixar.

### Uso rápido

```bash
cd envs/tensorflow-hpc
source scripts/env-common.sh            # ativa Spack + venv + libs CUDA
python scripts/check_tensorflow.py      # sanidade e dispositivos
python scripts/prepare_data.py          # SÓ no nó de login (Internet)
python -m pytest tests -q               # 17 testes

sbatch slurm/check_gpu.slurm                    # valida uso efetivo da GPU
sbatch slurm/mnist_cpu.slurm                    # cenário A: CPU em nó de CPU
sbatch slurm/mnist_gpu.slurm                    # cenário C: GPU no nó GPU
sbatch --export=ALL,TF_DEVICE=cpu \
       --job-name=tf-mnist-gpunode-cpu slurm/mnist_gpu.slurm   # cenário B
python scripts/compare_results.py --results-dir results        # relatório
```

O cenário B (CPU no mesmo nó da GPU) existe para isolar o efeito do dispositivo
do efeito do hardware do nó: comparar A × C mistura os dois.

### Conteúdo da pasta

| Arquivo | Papel |
|---|---|
| `spack.yaml` / `spack.lock` | intenção declarativa e decisão concretizada |
| `requirements.lock.txt` | versões pip exatas do TensorFlow e dependências |
| `src/` | `utils`, `data`, `model`, `train`, `evaluate`, `predict` |
| `scripts/` | `env-common`, `bootstrap-venv`, `prepare_data`, checks, `run_*`, `compare_results` |
| `slurm/` | jobs CPU, GPU e validação de GPU |
| `tests/` | pytest: dados, modelo, persistência, inferência e estatística |
| `docs/` | arquitetura, ambiente, fundamentos, experimentos, resultados, troubleshooting |
| `article/` | artigo científico em LaTeX (21 páginas), com diagramas TikZ e figuras medidas |
| `CLUSTER-INVENTORY.md` | estado observado, com nível de confiança por item |
| `PROJECT-STATUS.md` | Desired/Observed/Reconciliação, ADRs e riscos |
| `INSTALLATION-LOG.md` | comandos, gates, erros e desvios |
| `VALIDATION-REPORT.md` | testes executados e pendentes |
| `HANDOFF.md` | continuidade da sessão |

Documentação completa em [`envs/tensorflow-hpc/README.md`](envs/tensorflow-hpc/README.md).

### Artigo científico

O ambiente e os experimentos estão descritos em artigo em LaTeX, de autoria de
William da Silva Vianna, em [`envs/tensorflow-hpc/article/`](envs/tensorflow-hpc/article/):

> Ambiente Spack reproduzível com TensorFlow para comparação controlada de
desempenho entre CPU e GPU em cluster HPC

O artigo tem 21 páginas, 11 referências e traz três diagramas vetoriais em TikZ
(arquitetura em camadas, fluxo de uma repetição medida e operação em Slurm) e seis
figuras geradas a partir dos dados reais de execução. A Seção 3.3 apresenta, de
forma breve, a *skill* `spack-hpc-environment` que conduziu a implementação.

```bash
cd envs/tensorflow-hpc/article
latexmk -pdf -pdflatex=lualatex -interaction=nonstopmode -outdir=build main.tex
```

O `article/check_numbers.py` confere automaticamente que cada número publicado
confere com os artefatos medidos (`results/comparison/summary.json` e
`results/*/metrics.json`), evitando divergência entre texto e dados.

## Convenções

- Idioma: português (pt-BR) em instruções e documentação.
- `SKILL.md` é o núcleo; conteúdo volumoso vai para `references/` e é lido sob demanda.
- Skills de documentação **não inventam dados, resultados ou referências**: informações ausentes são marcadas explicitamente.
- Scripts e templates devem ser executáveis/compiláveis como estão.

## Licença

[MIT](LICENSE) © 2026 William da Silva Vianna.
