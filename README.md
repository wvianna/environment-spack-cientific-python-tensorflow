# environment-spack-cientific-python-tensorflow

Coleção de **skills para agentes de IA** (GitHub Copilot, Claude Code e
compatíveis com o formato `SKILL.md`). Cada skill empacota instruções, regras,
templates e scripts para que o agente execute uma tarefa especializada com
consistência.

O foco do repositório é a **criação de ambientes HPC reproduzíveis guiada pela
skill `spack-hpc-environment`**: a partir de uma necessidade científica, o agente
faz o inventário somente leitura do cluster, reconcilia o que já existe com o que
falta, declara o ambiente em `spack.yaml`, fixa a decisão em `spack.lock`, valida
com evidência e entrega o handoff.

O ambiente verificável que materializa esse processo é
[`envs/tensorflow-hpc/`](envs/tensorflow-hpc/) — computação científica em Python
com TensorFlow, suporte a GPU e um estudo de caso didático de aprendizado de
máquina.

Repositório: <https://github.com/wvianna/skills-agents>

## Estrutura

```
.github/skills/   # skills consumidas pelo GitHub Copilot (VS Code / GitHub)
.agents/skills/   # skills consumidas por agentes que leem .agents/skills
envs/             # ambientes construídos aplicando as skills
  tensorflow-hpc/ #   Python + TensorFlow (CPU/GPU) + estudo de caso MNIST + artigo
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

## Criando um ambiente com a skill `spack-hpc-environment`

O propósito deste repositório é que a criação de um ambiente HPC seja um
**procedimento reproduzível**, não um conjunto de comandos memorizados. A skill
`spack-hpc-environment` transforma uma necessidade científica em ambiente
declarável, validado e documentado.

### O modelo de três estados

Toda decisão exige explicitar três estados antes de instalar qualquer coisa:

| Estado | Conteúdo | Como é obtido |
|---|---|---|
| **Desired State** | aplicação, bibliotecas, versões, compilador, paralelismo, CPU/GPU, reprodutibilidade | entrevista progressiva com o usuário |
| **Observed State** | SO, CPU, memória, GPUs, scheduler, Spack, compiladores, pacotes instalados, externos, espaço, rede | inventário **somente leitura** |
| **Reconciliation Plan** | o que reutilizar, o que declarar externo, o que compilar, o que validar | comparação explícita dos dois acima |

A ordem de preferência da reconciliação é obrigatória — pular etapas produz
instalação redundante:

1. reutilizar instalação Spack já presente e compatível (`spack find`);
2. declarar externo o que a instituição já fornece (CUDA, MPI, BLAS);
3. reutilizar *build cache* confiável;
4. compilar apenas o que falta, com o mínimo de variantes.

### As sete fases

| Fase | Objetivo | Artefato |
|---|---|---|
| F0–F1 | contexto, limites e entrevista | Desired State registrado |
| F2 | inventário somente leitura do cluster | `CLUSTER-INVENTORY.md` |
| F3 | descoberta de pacotes, versões e variantes confirmadas | tabela de análise |
| F4 | plano de reconciliação e Gate A1 | `PROJECT-STATUS.md` |
| F5 | manifesto, concretização e instalação | `spack.yaml` + `spack.lock` |
| F6 | validação com evidência por tecnologia | `VALIDATION-REPORT.md` |
| F7 | encerramento e continuidade | `HANDOFF.md` |

### Portões de aprovação

Nenhuma etapa avança sozinha: cada uma tem um portão (A1 planejamento,
A2 preparação, A3 instalação, A4 validação operacional, A5 mudança de escopo), e
uma aprovação **não** cobre a etapa seguinte. As aprovações ficam registradas em
`INSTALLATION-LOG.md`.

### Como acionar

A skill é selecionada pela `description` do frontmatter. Basta descrever a
necessidade funcional — o usuário não precisa saber o nome do pacote:

> "Preciso treinar redes neurais com TensorFlow neste cluster, usando CPU e GPU,
> de forma reproduzível."

O agente então executa o inventário, confirma versões no repositório Spack local,
apresenta o plano e para no portão de aprovação. O produto final é sempre um
ambiente com manifesto, *lock*, registros de validação e handoff — nunca apenas
"um pacote instalado".

### Regras que evitam retrabalho

- Concentrar o trabalho de concretização no nó de login; `spack concretize` e
  `spack install` não rodam em nó de cálculo.
- Versionar `spack.yaml` **e** `spack.lock`: o primeiro declara a intenção, o
  segundo fixa a decisão.
- Não escrever na árvore institucional; toda instalação vai para o espaço do
  usuário.
- Registrar desvios como `SPEC_DEVIATION-NNN`, com causa e impacto.
- Não declarar `PASS` sem evidência executada.

## Resultado concreto: TensorFlow no HPC (`envs/tensorflow-hpc`)

O ambiente verificável deste repositório é o produto dessa skill: Python
científico via Spack **mais** TensorFlow 2.18 com suporte a GPU, e um estudo de
caso completo de classificação de dígitos no MNIST com comparação controlada
CPU × GPU, no cluster Escola de Sagres.

O entregável não é "um pacote instalado": é o ambiente declarado (`spack.yaml` +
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

O **PDF compilado é versionado** — [`article/build/main.pdf`](envs/tensorflow-hpc/article/build/main.pdf)
— para que o artigo possa ser lido sem instalação LaTeX completa:

```bash
cd envs/tensorflow-hpc/article
latexmk -pdf -pdflatex=lualatex -interaction=nonstopmode -outdir=build main.tex
```

Os artefatos intermediários (`.aux`, `.log`, `.bbl`, `.fls`) continuam ignorados;
apenas `build/main.pdf` é rastreado. Recompile antes de commitar para manter o PDF
sincronizado com o `.tex`.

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
