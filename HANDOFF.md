# HANDOFF — skills-agents

> Última atualização: **2026-12-11 15:00 BRT**
> Estado geral: 7 skills no repositório; ambiente `envs/tensorflow-hpc` criado e validado em CPU; **4 jobs deixados na fila** para retomada posterior.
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
| treino, avaliação e inferência em CPU | `CONCLUÍDO` | `results/smoke/` |
| 17 testes automatizados | `CONCLUÍDO` | `pytest tests -q` |
| uso efetivo da GPU | `PENDENTE` | jobs na fila |
| comparação CPU × GPU | `PENDENTE` | depende do anterior |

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

### 5.3 Jobs submetidos (deixados na fila)

| Job | Nome | Partição | Recurso | Cenário |
|---|---|---|---|---|
| 27254 | `tf-gpu-check` | `gpu` | 4 CPUs, 1 GPU, 15 min | valida uso efetivo da GPU |
| 27255 | `tf-mnist-cpu` | `cpu` | 16 CPUs, 32 GB, 60 min | A — CPU em nó de CPU |
| 27256 | `tf-mnist-gpu` | `gpu` | 8 CPUs, 1 GPU, 60 min | C — GPU |
| 27257 | `tf-mnist-gpunode-cpu` | `gpu` | 8 CPUs, 1 GPU, 60 min | B — CPU no nó GPU |

Todos `PENDING` no encerramento. **Não** foram cancelados: o usuário pediu para
mantê-los na fila para retomada.

### 5.4 Arquivos alterados nesta sessão

| Arquivo | Alteração |
|---|---|
| `README.md` | título/intro, descrição de `envs/`, seção nova de `tensorflow-hpc`, seção `sci-python` marcada como histórica, nome da skill corrigido |
| `.gitignore` | regras para `envs/*/venv/`, `.spack-env/`, `logs/`, `results/*/`, `data/*.npz` |
| `HANDOFF.md` | este arquivo |
| `envs/tensorflow-hpc/` | ambiente completo (código, jobs, testes, docs, registros) |

## 6. Pendências

| ID | Pendência | Observação |
|---|---|---|
| P-001 | Jobs 27254–27257 na fila | aguardar; 1 nó GPU com 2 GPUs disputadas |
| P-002 | Validar uso efetivo da GPU | `cat envs/tensorflow-hpc/results/gpu-check-*/check_gpu.json` |
| P-003 | Gerar comparação CPU × GPU | `python scripts/compare_results.py --results-dir results` |
| P-004 | Preencher `docs/RESULTS.md` §1.3 e §3 | após P-003 |
| P-005 | Atualizar `VALIDATION-REPORT.md` V5/V6 | após P-002 |
| P-006 | `git add` + commit de `envs/`, `README.md`, `HANDOFF.md` | não solicitado ainda |
| P-007 | `docs/` com arquivos deletados no working tree | `git status` mostra `D docs/SKILL_IMPLEMENTATION_REPORT.md`, `D docs/memorial-criacao-skill-spack.txt`, `D docs/memorial-skill.md`; decidir restaurar |
| P-008 | Adicionar cabeçalho de licença nos `SKILL.md` | opcional, não solicitado |
| P-009 | Executar os 11 cenários de `tests/scenarios/` da skill Slurm | comportamento agêntico; nenhum executado |
| P-010 | Sem réplicas nos experimentos | variância não caracterizada |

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

## 9. Retomada do trabalho de GPU

```bash
cd /home/william.vianna/spack/env-skill/envs/tensorflow-hpc
squeue -u "$USER"
sacct -j 27254,27255,27256,27257 --format=JobID,JobName,Partition,State,Elapsed,ExitCode
cat results/gpu-check-*/check_gpu.json        # esperar "result": "PASS"
source scripts/env-common.sh
python scripts/compare_results.py --results-dir results
```

Sem `"result": "PASS"` no `check_gpu.json`, **não** reporte speedup: o cenário C
não seria comparável. Ver `envs/tensorflow-hpc/docs/TROUBLESHOOTING.md` §5 e §13.
