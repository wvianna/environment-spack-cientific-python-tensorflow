# Relatório de implementação — skill `slurm-job-assistant`

> Data: **2026-12-11** · Repositório: `skills-agents` · Host: `mgt1`
> Autor da execução: agente GitHub Copilot · Responsável: William da Silva Vianna
> Estado: **VALIDADO estaticamente** · Nenhum job submetido

## 1. Resumo

Foi criada a skill `slurm-job-assistant` para planejar, preparar, validar e documentar
jobs SLURM em clusters HPC, com governança por gates, separação entre fato e hipótese e
continuidade entre sessões por `HANDOFF.md`.

A implementação seguiu o memorial `docs/memorial-skill.md`, com uma adaptação aprovada:
as fases 1 e 2 do memorial foram entregues juntas (arquitetura + `SKILL.md` +
referências), mantendo os gates e entregáveis.

## 2. Arquitetura implementada

```text
.agents/skills/slurm-job-assistant/
├── SKILL.md
├── references/
│   ├── slurm-best-practices.md
│   ├── cluster-discovery.md
│   ├── resource-estimation.md
│   ├── cpu-gpu-mpi.md
│   ├── storage-management.md
│   ├── troubleshooting.md
│   ├── reproducibility.md
│   ├── job-arrays.md
│   └── checkpoint-recovery.md
├── templates/
│   ├── sbatch.slurm
│   ├── README.md
│   ├── STATUS.md
│   ├── DECISIONS.md
│   ├── HANDOFF.md
│   ├── execution-manifest.md
│   ├── .gitignore
│   └── cluster-profile/
│       ├── cluster.yaml
│       ├── partitions.yaml
│       ├── software.yaml
│       └── storage.yaml
├── profiles/
│   └── README.md
├── scripts/
│   ├── validate-sbatch.sh
│   ├── inspect-job.sh
│   └── generate-manifest.py
└── tests/
    ├── README.md
    ├── RESULTS.md
    ├── test-syntax.sh
    ├── test-templates.sh
    ├── test-gitignore.sh
    └── scenarios/  (11 arquivos)
```

Publicação: `.github/skills/slurm-job-assistant` é um symlink relativo para a pasta
canônica em `.agents/skills/`, permitindo descoberta pelos dois caminhos sem duplicar
conteúdo.

Total: **41 arquivos** + 1 symlink.

## 3. Arquivos criados

| Grupo | Quantidade | Conteúdo |
|---|---|---|
| Núcleo | 1 | `SKILL.md` (233 linhas, descrição com 752 caracteres) |
| Referências | 9 | práticas, descoberta, estimativa, modelos, storage, troubleshooting, reprodutibilidade, arrays, checkpoint |
| Templates | 11 | job, README, STATUS, DECISIONS, HANDOFF, manifesto, `.gitignore`, 4 YAMLs de perfil |
| Perfis | 1 | esquema e regras de proveniência |
| Scripts | 3 | validador estático, inspetor read-only, gerador de manifesto |
| Testes | 16 | 3 suítes, 11 cenários, README e RESULTS |

## 4. Arquivos existentes alterados

| Arquivo | Alteração | Gate |
|---|---|---|
| `README.md` | nova linha na tabela de skills | A4, diff aprovado |
| `HANDOFF.md` | estado real, estrutura, arquivos, pendências e correção de caminho/host | A4, diff aprovado |

## 5. Decisões registradas

| ID | Decisão | Justificativa |
|---|---|---|
| D-001 | Canônica em `.agents/skills/` + symlink em `.github/skills/` | mesmo padrão da skill Spack; descoberta dupla sem duplicação |
| D-002 | Scripts com hífen | consistência com `spack-hpc-environment` |
| D-003 | Fases 1 e 2 do memorial entregues juntas | aprovação explícita do plano da FASE 0 |
| D-004 | Ciclo de vida do job nesta skill; ambiente na skill Spack | evita duplicação de conteúdo |
| D-005 | Perfis apenas como esquema, com `unknown` e proveniência | não inventar fatos de cluster |
| D-006 | Compilação fora do job como padrão | portabilidade e medição limpa |
| D-007 | `generate-manifest.py` somente stdlib | `PyYAML` ausente no ambiente |
| D-008 | 11 cenários de comportamento | cobrir todos os cenários do memorial |
| D-009 | `.gitignore` do job preserva `results/` e `logs/evidencias/` | evidência científica não é lixo |

## 6. Funcionalidades implementadas

- Fluxo F0–F7: contexto, entrevista, descoberta, planejamento, geração, validação,
  execução/monitoramento, reprodutibilidade.
- Classificação obrigatória: VERIFICADO, FORNECIDO, ESTIMADO, DESCONHECIDO.
- Estados RASCUNHO, VALIDADO e EXECUTADO, com critérios objetivos.
- Gates A0–A7, inclusive A6 específico para `sbatch`.
- Templates com placeholders seguros; job que falha explicitamente antes de executar
  quando não configurado.
- Validador estático que nunca executa `sbatch`.
- Inspetor somente leitura com validação de `JOBID` contra injeção.
- Manifesto com colunas separadas de previsto e medido.
- Handoff com as 12 instruções obrigatórias.
- Referência a 11 cenários comportamentais.

## 7. Funcionalidades não implementadas

| Item | Motivo |
|---|---|
| Perfil real do cluster | exige descoberta read-only autorizada (F2/Gate A1) |
| Execução dos 11 cenários agênticos | exige sessões reais; registrados como NÃO EXECUTADOS |
| `sbatch --test-only` | validação remota depende de Gate A5 |
| Harness automatizado de conversa | fora do escopo desta entrega |
| Commit/push | não solicitado |

## 8. Resultados dos testes

| Suíte | Verificações | Passou | Falhou |
|---|---|---|---|
| `test-syntax.sh` | 21 | 21 | 0 |
| `test-templates.sh` | 58 | 58 | 0 |
| `test-gitignore.sh` | 12 | 12 | 0 |
| **Total** | **91** | **91** | **0** |

Detalhes e defeitos corrigidos em `tests/RESULTS.md`.

## 9. Revisão final — 13 itens

| # | Item | Resultado | Evidência |
|---|---|---|---|
| 1 | Diretório correto | APROVADO | `.agents/skills/slurm-job-assistant` + symlink |
| 2 | Formato `SKILL.md` compatível | APROVADO | frontmatter válido, `name` = pasta |
| 3 | Descrição permite descoberta | APROVADO | 752 chars, gatilhos Slurm/GPU/MPI/array |
| 4 | Referências completas | APROVADO | 9 arquivos, 12 links resolvidos |
| 5 | Templates consistentes | APROVADO | 58 verificações |
| 6 | Scripts funcionam | APROVADO | fluxo completo testado |
| 7 | Testes reproduzíveis | APROVADO | `mktemp`, 91/91 |
| 8 | Sem caminhos absolutos indevidos | APROVADO | teste dedicado |
| 9 | Sem configuração de cluster universalizada | APROVADO | placeholders e `unknown` |
| 10 | `.gitignore` preserva evidência | APROVADO | 12 verificações |
| 11 | HANDOFF permite continuidade | APROVADO | 13 itens numerados |
| 12 | Aprovações explícitas | APROVADO | gates A0–A7 no `SKILL.md` |
| 13 | Nenhuma submissão automática | APROVADO | scripts sem invocação; teste dedicado |

## 10. Como ativar e testar

**No repositório:** a skill já está em `.agents/skills/` e visível via
`.github/skills/`. No VS Code, ela é descoberta pelo nome e pela `description`.

**Nível de usuário:**

```bash
cp -r .agents/skills/slurm-job-assistant ~/.copilot/skills/
# ou
cp -r .agents/skills/slurm-job-assistant ~/.agents/skills/
```

**Prompts de teste:**

```text
Planeje um job OpenMP com 16 threads para processar uma matriz de 4 GB na partição cpu.
Prepare um job CUDA para uma GPU, mas não submeta nada.
Meu job falhou com OUT_OF_MEMORY; leia os logs e proponha correção.
```

**Testes automatizados:**

```bash
cd .agents/skills/slurm-job-assistant
bash tests/test-syntax.sh && bash tests/test-templates.sh && bash tests/test-gitignore.sh
```

## 11. Recomendações

1. Autorizar uma descoberta read-only do cluster e preencher um perfil real em
   `profiles/`, com data e proveniência.
2. Autorizar um `sbatch --test-only` em job trivial para validar a integração (Gate A5).
3. Executar os 11 cenários em sessões reais e atualizar `tests/RESULTS.md`.
4. Opcional: adicionar CI executando as três suítes a cada commit.
5. Em ambiente Windows, substituir o symlink por cópia ou junction.

## 12. Garantias de segurança

- Nenhum `sbatch`, `srun` interativo, `scancel`, `scontrol update` ou `sacctmgr` foi
  executado.
- As únicas consultas ao scheduler foram `squeue`, `scontrol show job` e `sacct`, em
  modo leitura, durante testes de `inspect-job.sh`.
- Nenhum arquivo de cluster foi modificado.
- Nenhum commit foi criado.
