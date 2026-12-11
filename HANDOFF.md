# HANDOFF — skills-agents

> Última atualização: **2026-12-11 16:55 BRT**
> Estado geral: 7 skills no repositório; `envs/tensorflow-hpc` validado em **CPU
e GPU**
> com estatística (3 repetições); **artigo científico em LaTeX compilado**
> (21 páginas, autor William da Silva Vianna). Speedup medido:
> **4,12× (IC95 4,08–4,17)**.
> Sessão/agente: GitHub Copilot · Nó de trabalho: `mgt1` · Branch: `main` (HEAD `35bf055`)

## 1. Identificação

- Repositório: `skills-agents` — https://github.com/wvianna/skills-agents
- Diretório local: `/home/william.vianna/spack/env-skill`
- Branch: `main` (HEAD `35bf055`, `feat: adiciona skills agênticas de HPC, LaTeX e SDD`)
- Responsável: William da Silva Vianna

## 2. Objetivo do usuário

1. Manter uma coleção de skills de agentes (Copilot/Claude Code) organizada, documentada e licenciada.
2. **Nesta sessão:** criar o ambiente Spack + TensorFlow conforme
   `docs/memorial-spack-tensorflow.md`, com estudo de caso MNIST e comparação
   CPU × GPU, atualizando `README.md`, `.gitignore` e `HANDOFF.md`.

## 3. Requisitos originais

| ID | Requisito | Status |
|---|---|---|
| R-001 | `.gitignore` adequado ao conteúdo do repo | `CONCLUÍDO` (ampliado nesta sessão) |
| R-002 | `README.md` descrevendo estrutura e skills | `CONCLUÍDO` (atualizado) |
| R-003 | Licença MIT | `CONCLUÍDO` |
| R-004 | Documentar a diferença entre `.github/` e `.agents/` | `CONCLUÍDO` |
| R-005 | Ambiente Spack + TensorFlow (memorial) | `CONCLUÍDO` em CPU; GPU `PENDENTE` |
| R-006 | `README.md`, `.gitignore` e `HANDOFF.md` atualizados | `CONCLUÍDO` |

## 4. Estrutura do repositório

```
.github/skills/   # 4 skills + symlink slurm-job-assistant
                  #   sdd-software, artigo-cientifico-latex,
                  #   monografia-engenharia-latex, ai-prompt-engineering-safety-review
.agents/skills/   # 3 skills: spack-hpc-environment, convert-documents-to-markdown,
                  #             slurm-job-assistant
envs/             # produto das skills
  tensorflow-hpc/ #   ambiente Spack + TensorFlow + estudo de caso MNIST
docs/             # memoriais e relatórios
```

Formato: cada skill é uma pasta com `SKILL.md` (frontmatter `name` + `description`) e, opcionalmente, `references/`, `rules/`, `templates/`, `workflows/`, `scripts/`, `profiles/`.

## 5. Trabalho desta sessão

### 5.1 Ambiente `envs/tensorflow-hpc`

| Item | Estado | Evidência |
|---|---|---|
| `spack.yaml` + `spack.lock` | `CONCLUÍDO` | 6 raízes; nenhuma compilação (todas já instaladas) |
| view com Python 3.11.7 e base científica | `CONCLUÍDO` | `.spack-env/view` |
| venv com TensorFlow 2.18.0 + Keras 3.6.0 + CUDA 12.5 | `CONCLUÍDO` | `requirements.lock.txt` |
| dataset MNIST (50k/10k/10k, checksum verificado) | `CONCLUÍDO` | `data/mnist.npz` |
| treino, avaliação e inferência | `CONCLUÍDO` | `results/cpuA-job27272/`, `b-job27274/`, `c-job27273/` |
| 31 testes automatizados | `CONCLUÍDO` | `pytest tests -q` |
| uso efetivo da GPU NVIDIA A2 | `CONCLUÍDO` | `check_gpu.json` → `PASS`, 92% de utilização, driver 550.54.14 |
| comparação CPU × GPU com 3 repetições | `CONCLUÍDO` | **4,12× (IC95 4,08–4,17)** |

Fila vazia. Os três cenários concluíram com `ExitCode 0:0`, `omp_num_threads=8`
e `repeats=3`. A rodada anterior (v1) foi descartada por defeitos metodológicos
registrados em `docs/EXPERIMENTS.md` §4 e §5.

Decisão central (ADR-001): TensorFlow vem do wheel oficial em uma venv empilhada
sobre a view do Spack — compilar `py-tensorflow` exigiria Bazel 6.5 e horas de
build no nó de login.

### 5.2 Restrição descoberta: rede

> **Somente `mgt1` tem acesso à Internet.** `bartolomeu-dias`, `vasco-da-gama` e
> `pedro-alvares-cabral` não têm.

Implementado:

- `prepare_data.py` recusa rodar dentro de alocação Slurm (detecta `SLURM_JOB_ID`);
- `bootstrap-venv.sh` recusa igualmente (`exit 3`);
- jobs Slurm saem com `exit 4` se `data/mnist.npz` não existir, sem tentar baixar;
- dataset em `/home` (NFS), visível em todos os nós.

Documentação: `envs/tensorflow-hpc/data/README.md`.

### 5.3 Jobs executados

| Job | Nome | Partição | Nó | Dispositivo | Elapsed | Exit |
|---|---|---|---|---|---|---|
| 27272 | `tf-mnist-cpu` | `cpu` | `vasco-da-gama` | `/CPU:0` | 1:36 | 0:0 |
| 27273 | `tf-mnist-gpu` | `gpu` | `pedro-alvares-cabral` | `/GPU:0` | 0:52 | 0:0 |
| 27274 | `tf-mnist-gpunode-cpu` | `gpu` | `pedro-alvares-cabral` | `/CPU:0` | 1:36 | 0:0 |
| 27254 | `tf-gpu-check` | `gpu` | `pedro-alvares-cabral` | `/GPU:0` | 0:19 | 0:0 |

Todos concluídos; fila vazia. Cada cenário rodou 3 repetições completas.

### 5.4 Resultados

| Cenário | Mediana (s) | CV % | Acurácia de teste |
|---|---|---|---|
| A — CPU (`vasco-da-gama`) | 20,758 | 2,31 | 0,9895 |
| B — CPU (`pedro-alvares-cabral`) | 21,595 | 0,95 | 0,9895 |
| C — GPU (`pedro-alvares-cabral`) | **5,235** | 0,37 | **0,9912** |

- **Speedup B×C = 4,12× (IC95 4,08–4,17, ±1,0%)** — mesmo nó.
- A×C = 3,96× (inclui diferença de hardware entre nós).
- A e B deram acurácia **idêntica**, validando reprodutibilidade dos dados/semente.

### 5.5 Artigo científico

Produzido com a skill `artigo-cientifico-latex`, em
[`envs/tensorflow-hpc/article/`](envs/tensorflow-hpc/article/):
*Ambiente Spack reproduzível com TensorFlow para comparação controlada de
desempenho entre CPU e GPU em cluster HPC*, autoria de William da Silva Vianna.

| Item | Valor |
|---|---|
| Páginas | 21 |
| Referências | 11 (todas citadas e resolvidas) |
| Diagramas | 3 em TikZ vetorial: arquitetura, fluxo de repetição, operação Slurm |
| Figuras | 6, geradas de `metadata.json`/`metrics.json` reais |
| Seção sobre a skill | 3.3 (sete fases, cinco portões, artefatos) |
| Erros de compilação | 0 · citações indefinidas 0 · overfull 0,71 pt residual |
| Verificação numérica | `article/check_numbers.py` → 27 valores conferem |

Compilação (o cluster não tem `brazil.ldf`, `multirow`, `pgfplots` nem fontes T1;
o preâmbulo foi adaptado):

```bash
cd envs/tensorflow-hpc/article
latexmk -pdf -pdflatex=lualatex -interaction=nonstopmode -outdir=build main.tex
python check_numbers.py
```

### 5.6 Arquivos alterados nesta sessão

| Arquivo | Alteração |
|---|---|
| `README.md` | foco em "como criar um ambiente com a skill"; seção histórica de `envs/sci-python` **removida**; estrutura e descrição de `envs/` atualizadas; artigo registrado |
| `.gitignore` | regras para `envs/*/venv/`, `.spack-env/`, `logs/`, `results/*/`, `data/*.npz`; em `article/`, ignora `build/*` **exceto** `main.pdf` |
| `HANDOFF.md` | este arquivo |
| `envs/tensorflow-hpc/` | ambiente completo (código, jobs, testes, docs, registros) e artigo em `article/` |

## 6. Pendências

| ID | Pendência | Observação |
|---|---|---|
| P-001 | `git add` + commit de `envs/`, `README.md`, `HANDOFF.md` | não solicitado ainda |
| P-002 | `docs/` com arquivos deletados no working tree | `git status` mostra `D docs/SKILL_IMPLEMENTATION_REPORT.md`, `D docs/memorial-criacao-skill-spack.txt`, `D docs/memorial-skill.md`; decidir restaurar |
| P-003 | Adicionar cabeçalho de licença nos `SKILL.md` | opcional, não solicitado |
| P-004 | Executar os 11 cenários de `tests/scenarios/` da skill Slurm | comportamento agêntico; nenhum executado |
| P-005 | Ampliar n dos experimentos, se necessário | n=3 já deu CV 0,37–2,31% |
| P-006 | Submeter o artigo a congresso/periódico | PDF pronto e versionado em `article/build/main.pdf`; definir venue e adaptar template se necessário |
| P-007 | Adicionar DOI/URL das referências de conferência | `gamblin2015spack` e `yoo2003slurm` têm DOI; demais serão validados na submissão |
| P-008 | Recompilar o PDF ao alterar `.tex`/`.bib` | `latexmk -pdf -pdflatex=lualatex -outdir=build main.tex` antes de commitar |

## 7. Notas para quem continuar

- Não existe `package.json`, Makefile ou CI — é repositório de conteúdo
  (Markdown + scripts shell + um ambiente Python), sem build.
- O `README.md` e o `HANDOFF.md` da raiz estão **não versionados** (`?? README.md`).
- A árvore Spack do usuário (`~/spack`, 38 GB) é compartilhada com outros
  projetos. Não remova nada dela sem aprovação.
- `envs/tensorflow-hpc/spack.lock` é a fonte de verdade do ambiente. Não
  reconcretize sem necessidade: decisões se perdem.
- Keras está fixado em `3.6.0` de propósito (ADR-004). Não faça upgrade sem
  testar `model.save()` com NumPy 1.26.4.
- Os tempos do smoke test (`results/smoke/`) **não** são evidência de desempenho:
  conjunto reduzido e nó de login.
- A divisão `.github/` vs `.agents/` é apenas de **onde o cliente procura**: a
  mesma skill precisa ser duplicada ou linkada para ser visível nos dois.
- `slurm-job-assistant` é canônica em `.agents/skills/` e exposta por symlink em
  `.github/skills/`.
- Tutorial de referência clonado em `~/spack/tutorial-slurm-benchmarks-cpuXgpu`
  (fora do repo); o `AGENTS.md` dele trata de ESP8266, não do tutorial Slurm.
- Idioma do repositório: português (pt-BR).

## 8. Comandos de verificação rápida

```bash
cd /home/william.vianna/spack/env-skill

git status --short
git log --oneline -3
ls -l .github/skills

# ambiente TensorFlow
ls -lh envs/tensorflow-hpc/spack.lock
envs/tensorflow-hpc/venv/bin/python -c "import tensorflow as tf; print(tf.__version__)"
ls -lh envs/tensorflow-hpc/data/mnist.npz

# fila e resultados
squeue -u "$USER"
ls envs/tensorflow-hpc/results/

# handoff detalhado (22 itens) do ambiente
sed -n '1,45p' envs/tensorflow-hpc/HANDOFF.md
```

## 9. Reprodução dos experimentos

```bash
cd /home/william.vianna/spack/env-skill/envs/tensorflow-hpc
squeue -u "$USER"
sacct -j 27272,27273,27274 --format=JobID,JobName,Partition,State,Elapsed,ExitCode
cat results/c-job27273/check_gpu.json          # PASS, 92% de utilização
grep omp_num_threads results/*/slurm-context.txt

source scripts/env-common.sh
python scripts/compare_results.py --results-dir results

# reexecutar tudo (3 repetições por cenário)
sbatch slurm/mnist_cpu.slurm
sbatch slurm/mnist_gpu.slurm
sbatch --export=ALL,TF_DEVICE=cpu --job-name=tf-mnist-gpunode-cpu slurm/mnist_gpu.slurm
```

Critérios ao interpretar novas execuções:

- `"result": "PASS"` no `check_gpu.json` — sem isso, o cenário C não é comparável.
- `omp_num_threads` igual ao `--cpus-per-task` — sem isso, oversubscription.
- `repeats >= 3` — sem isso, não há desvio padrão (relatório marca n=1).
- O par principal do speedup é o de **mesmo nó** (B×C).

Ver `envs/tensorflow-hpc/docs/TROUBLESHOOTING.md` §5 e §13.
