# Criação da Skill `slurm-job-assistant` — Assistente Agêntico para Planejamento e Preparação de Jobs HPC

## 1. Objetivo geral

Utilize o comando `create-skill` para criar uma skill especializada denominada **`slurm-job-assistant`**, destinada ao planejamento, preparação, configuração, validação e documentação de jobs em clusters de Computação de Alto Desempenho (HPC) que utilizam o gerenciador de filas SLURM.

A skill deverá atuar como um assistente técnico especializado em HPC, capaz de interagir com o usuário, compreender os requisitos de uma aplicação computacional, identificar os recursos necessários, caracterizar o cluster, propor configurações de execução e gerar arquivos de submissão SLURM.

O objetivo não é simplesmente gerar arquivos `.slurm`, mas proporcionar um fluxo de trabalho organizado, documentado, reproduzível e com governança humana.

A skill deverá utilizar como referência principal o repositório:

https://github.com/wvianna/tutorial-slurm-benchmarks-cpuXgpu

Repositório local esperado:

`~/Nextcloud/git/tutorial-slurm-benchmarks-cpuXgpu`

Caso o workspace atual não corresponda a esse diretório, identifique o repositório disponível e confirme sua localização antes de realizar modificações.

---

# 2. Diretrizes fundamentais de desenvolvimento

A implementação deverá respeitar os seguintes princípios:

1. **Aprovação por etapas:** nenhuma etapa importante deverá ser considerada aprovada automaticamente.
2. **Preservação do workspace:** não sobrescrever ou remover arquivos existentes sem autorização.
3. **Modularidade:** manter o arquivo principal SKILL.md conciso, utilizando referências externas para conhecimentos especializados.
4. **Independência de cluster:** não assumir que diferentes clusters possuem a mesma configuração.
5. **Reprodutibilidade:** registrar as configurações, versões, decisões e resultados das execuções.
6. **Continuidade agêntica:** permitir que outro agente continue o trabalho em uma sessão futura.
7. **Segurança:** não submeter, cancelar ou modificar jobs reais sem autorização explícita.
8. **Transparência:** distinguir informações verificadas, fornecidas pelo usuário, estimadas e desconhecidas.
9. **Incrementalidade:** modificar apenas os arquivos necessários para cada etapa.
10. **Rastreabilidade:** registrar alterações, justificativas e aprovações.

Não invente informações sobre o cluster, recursos disponíveis, módulos, partições ou configurações de hardware.

Quando não houver informações suficientes, a skill deverá perguntar ao usuário ou registrar explicitamente a incerteza.

# 3. FASE 0 — Inspeção do workspace e planejamento

Antes de criar qualquer arquivo:

1. Identifique o diretório raiz do workspace.
2. Examine a estrutura de diretórios existente.
3. Localize e leia os seguintes arquivos, caso existam:
   - AGENTS.md
   - README.md
   - CONTRIBUTING.md
   - .gitignore
   - Documentação do projeto.
4. Examine o repositório Git:
   - branch atual;
   - estado do working tree;
   - arquivos modificados;
   - arquivos não rastreados;
   - commits recentes, quando relevantes.
5. Examine o tutorial SLURM existente.
6. Identifique exemplos de:
   - jobs CPU;
   - jobs GPU;
   - CUDA;
   - OpenMP;
   - MPI;
   - arrays;
   - dependências entre jobs;
   - checkpoint;
   - monitoramento;
   - análise de desempenho.
7. Identifique os padrões de desenvolvimento de skills utilizados pelo GitHub Copilot disponível no ambiente.

**Atenção:** investigue inconsistências documentais. Existe uma possível inconsistência previamente identificada no AGENTS.md da raiz, que aparentemente apresenta instruções relacionadas a um projeto de monitoramento térmico com ESP8266, e não ao tutorial SLURM.

Confirme essa situação. Não altere o arquivo automaticamente.

Caso existam instruções conflitantes, apresente o problema e aguarde autorização.

### Entregável da FASE 0

Apresente um relatório contendo:

- estrutura atual do workspace;
- localização do repositório;
- documentação encontrada;
- inconsistências identificadas;
- recursos disponíveis;
- arquitetura proposta para a skill;
- arquivos que serão criados;
- arquivos existentes que eventualmente precisarão ser modificados.

**Interrompa o trabalho e solicite aprovação antes de iniciar a implementação.**

# 4. FASE 1 — Arquitetura da skill

Crie uma skill modular com o nome:

`slurm-job-assistant`

Utilize o padrão de localização e descoberta de skills efetivamente suportado pelo ambiente GitHub Copilot instalado.

Não presuma que o diretório `.agents/skills/` é obrigatório. Primeiro verifique o padrão adotado pelo workspace e pelas ferramentas disponíveis.

A arquitetura lógica desejada é:

```text
slurm-job-assistant/
│
├── SKILL.md
│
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
│
├── templates/
│   ├── sbatch.slurm
│   ├── README.md
│   ├── STATUS.md
│   ├── HANDOFF.md
│   ├── DECISIONS.md
│   ├── execution-manifest.md
│   └── .gitignore
│
├── scripts/
│   ├── validate_sbatch.sh
│   ├── inspect_job.sh
│   └── generate_manifest.py
│
└── tests/
    ├── test_syntax.sh
    ├── test_templates.sh
    ├── test_gitignore.sh
    └── scenarios/
        ├── cpu-single.md
        ├── cpu-openmp.md
        ├── gpu-cuda.md
        ├── mpi.md
        ├── python.md
        ├── job-array.md
        └── incomplete-requirements.md
```

Essa estrutura representa os componentes desejados. Adapte nomes e localização quando necessário para atender aos padrões reais do GitHub Copilot.

Evite duplicação de documentação.

## 4.1. SKILL.md

O arquivo principal deverá conter:

- Identificação e descrição da skill.
- Quando utilizá-la.
- Objetivo e escopo.
- Fluxo operacional.
- Regras de interação com o usuário.
- Governança e aprovações.
- Regras de segurança.
- Critérios de continuidade.
- Referências aos documentos auxiliares.
- Instruções de atualização dos arquivos de estado.

O SKILL.md deverá orientar o agente a consultar as referências pertinentes conforme a tarefa, sem carregar indiscriminadamente toda a documentação.

# 5. FASE 2 — Entrevista técnica e levantamento de requisitos

A skill deverá começar suas atividades compreendendo o problema computacional.

Não gerar imediatamente um arquivo sbatch.slurm.

Realizar uma entrevista progressiva, utilizando perguntas conversacionais. Não apresentar formulários extensos quando uma pergunta por vez for suficiente.

Investigar:

### 5.1. Objetivo computacional

- Qual é o objetivo da aplicação?
- Qual problema será resolvido?
- Qual resultado se espera obter?
- Trata-se de uma execução única ou de experimentos repetidos?

### 5.2. Aplicação e tecnologias

Identificar:

- C;
- C++;
- Python;
- Fortran;
- CUDA;
- OpenMP;
- MPI;
- MATLAB;
- outras tecnologias.

Investigar compiladores, bibliotecas, dependências e ambientes necessários.

### 5.3. Recursos computacionais

Identificar:

- CPU;
- quantidade de nós;
- quantidade de tarefas;
- quantidade de CPUs por tarefa;
- quantidade de threads;
- memória RAM;
- GPU;
- quantidade de GPUs;
- modelo de GPU;
- memória da GPU;
- tempo estimado;
- requisitos de armazenamento.

### 5.4. Estratégia de paralelismo

Determinar se a aplicação utiliza:

- execução sequencial;
- paralelismo OpenMP;
- paralelismo MPI;
- CUDA;
- MPI + OpenMP;
- processamento independente;
- arrays de jobs;
- pipeline com dependências.

### 5.5. Dados e armazenamento

Investigar:

- localização dos dados;
- volume dos dados;
- diretório de trabalho;
- diretório temporário;
- scratch;
- armazenamento dos resultados;
- necessidade de transferência de dados;
- política de preservação dos resultados.

### 5.6. Informações desconhecidas

Quando o usuário não souber estimar determinado recurso:

1. Solicitar informações adicionais relevantes.
2. Consultar a documentação existente.
3. Propor uma estimativa inicial fundamentada, se possível.
4. Identificar explicitamente a estimativa como hipótese.
5. Registrar que a configuração precisa ser refinada após uma execução piloto.

Nunca transformar uma estimativa em informação comprovada.

Ao final, produzir um documento de requisitos para aprovação.

# 6. FASE 3 — Descoberta e caracterização do cluster

A skill deverá separar conhecimento geral sobre SLURM de informações específicas do cluster.

Quando houver acesso autorizado ao cluster, utilizar comandos de consulta como:

```bash
sinfo -o "%P %a %l %D %c %m %G %N"

scontrol show partition

scontrol show nodes

sinfo -N -l

module avail
```

Quando necessário, consultar também:

```bash
sacctmgr show associations

scontrol show config

sinfo --summarize
```

Os comandos devem ser utilizados conforme as permissões e a disponibilidade do ambiente.

Investigar:

- sistema operacional;
- versão do SLURM;
- partições;
- limites de tempo;
- quantidade de nós;
- CPUs por nó;
- memória por nó;
- GPUs;
- modelos de GPU;
- configuração GRES/TRES;
- módulos;
- compiladores;
- CUDA;
- MPI;
- sistemas de arquivos;
- políticas de armazenamento.

Quando não houver conexão SSH:

- solicitar ao usuário a saída dos comandos necessários;
- aceitar arquivos de configuração fornecidos;
- trabalhar com um perfil previamente documentado;
- registrar o que não foi possível verificar.

Não utilizar comandos de administração ou alteração de configuração do cluster.

## 6.1. Perfis reutilizáveis de cluster

Implementar suporte a perfis reutilizáveis.

Exemplo:

```text
profiles/
└── hpc-escola-sagres/
    ├── cluster.yaml
    ├── partitions.yaml
    ├── software.yaml
    └── storage.yaml
```

Os perfis devem registrar:

- nome do cluster;
- data de atualização;
- origem das informações;
- recursos identificados;
- partições;
- políticas;
- módulos;
- sistemas de arquivos;
- informações desconhecidas;
- limitações conhecidas.

Nunca atualizar um perfil com informações não verificadas sem identificá-las como hipóteses.

# 7. FASE 4 — Planejamento e seleção do modelo de execução

A skill deverá reconhecer e selecionar os seguintes modelos:

| Modelo | Finalidade |
|---|---|
| cpu-single | Aplicações sequenciais |
| cpu-openmp | Paralelismo OpenMP |
| cpu-mpi | Aplicações MPI |
| gpu-cuda | Aplicações CUDA |
| gpu-multiple | Múltiplas GPUs |
| hybrid-mpi-openmp | MPI + OpenMP |
| python | Aplicações Python |
| job-array | Execuções independentes |
| job-dependency | Jobs dependentes |
| interactive | Execuções interativas |

A seleção deverá considerar:

- requisitos do programa;
- características do cluster;
- recursos disponíveis;
- compatibilidade de software;
- políticas de escalonamento.

Apresentar ao usuário a configuração proposta e sua justificativa.

Solicitar aprovação antes da geração definitiva dos arquivos.

# 8. FASE 5 — Geração dos arquivos do projeto

Todos os arquivos gerados deverão ficar em uma pasta independente, dentro de `jobs/`, na raiz do projeto ou no local previamente aprovado pelo usuário.

Exemplo:

```text
workspace/
│
├── jobs/
│   └── experimento_cpu_gpu/
│       ├── sbatch.slurm
│       ├── README.md
│       ├── STATUS.md
│       ├── HANDOFF.md
│       ├── DECISIONS.md
│       ├── execution-manifest.md
│       ├── .gitignore
│       └── logs/
│
└── ...
```

Nunca colocar os arquivos de execução diretamente na raiz do repositório sem necessidade ou autorização.

## 8.1. sbatch.slurm

Criar um arquivo de submissão que funcione como rascunho inicial.

Deverá incluir, quando aplicável:

- `--job-name`;
- `--partition`;
- `--nodes`;
- `--ntasks`;
- `--ntasks-per-node`;
- `--cpus-per-task`;
- `--mem` ou `--mem-per-cpu`;
- `--time`;
- diretivas para GPU;
- `--output`;
- `--error`;
- diretório de execução;
- carregamento de módulos;
- ativação de ambientes;
- configuração de variáveis;
- tratamento de sinais;
- execução da aplicação;
- registro de informações do job.

O arquivo deverá apresentar comentários explicativos e indicar claramente os parâmetros que ainda precisam de preenchimento.

Exemplo de cabeçalho:

```bash
#!/bin/bash

# =====================================================
# RASCUNHO DE JOB SLURM
# Projeto: experimento_cpu_gpu
# Status: RASCUNHO
# Skill: slurm-job-assistant
# =====================================================

#SBATCH --job-name=experimento
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -Eeuo pipefail

echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "Node: ${SLURMD_NODENAME:-N/A}"
echo "Start: $(date)"

# TODO: carregar módulos
# module load gcc

# TODO: ativar ambiente

# TODO: executar aplicação
# ./programa

echo "End: $(date)"
```

O modelo é ilustrativo. Os parâmetros efetivos devem ser derivados dos requisitos aprovados e das características verificadas do cluster.

Garantir que os diretórios necessários aos arquivos de saída estejam preparados antes da submissão.

## 8.2. README.md

Documentar:

- objetivo do job;
- descrição da aplicação;
- requisitos;
- recursos;
- pré-requisitos;
- dependências;
- instruções de preparação;
- instruções de validação;
- como submeter;
- como monitorar;
- como consultar os resultados;
- limitações conhecidas.

## 8.3. STATUS.md

Representar o estado atual do trabalho.

Incluir:

- identificação;
- objetivo;
- etapa atual;
- estado geral;
- requisitos levantados;
- configuração atual;
- arquivos criados;
- testes realizados;
- pendências;
- riscos;
- próxima ação recomendada;
- data da última atualização.

Não utilizar percentuais de progresso arbitrários. Quando utilizados, devem corresponder a critérios objetivos.

## 8.4. DECISIONS.md

Manter o histórico cronológico das decisões.

Formato:

```markdown
# Histórico de decisões

## DEC-001 — Seleção da partição

Data: AAAA-MM-DD

Contexto:
Descrição do problema.

Decisão:
Descrição da decisão tomada.

Justificativa:
Motivo técnico.

Alternativas avaliadas:
Alternativas consideradas.

Impactos:
Consequências da decisão.

Aprovação:
Usuário ou responsável.

Status:
Proposta / Aprovada / Rejeitada / Substituída.
```

Não registrar decisões propostas como se fossem decisões aprovadas.

## 8.5. HANDOFF.md

Criar um documento destinado à transferência do trabalho para outro agente ou sessão agêntica.

Deverá conter:

- identificação do projeto;
- objetivo original;
- contexto técnico;
- estado atual;
- decisões aprovadas;
- configuração atual do SLURM;
- arquivos existentes;
- testes realizados;
- resultados obtidos;
- problemas encontrados;
- hipóteses;
- pendências;
- próximas ações;
- restrições.

Adicionar obrigatoriamente:

```markdown
# Instruções para o próximo agente

1. Leia o AGENTS.md aplicável.
2. Leia este HANDOFF.md.
3. Leia STATUS.md.
4. Leia DECISIONS.md.
5. Leia README.md.
6. Inspecione o sbatch.slurm existente.
7. Verifique o estado do Git antes de modificar arquivos.
8. Não repita perguntas já respondidas e documentadas.
9. Não descarte decisões anteriormente aprovadas.
10. Não execute submissões sem autorização explícita.
11. Retome a partir da primeira atividade pendente.
12. Atualize os documentos ao concluir cada etapa relevante.
```

O HANDOFF deverá ser atualizado ao final de cada sessão significativa e antes de transferir o trabalho.

## 8.6. execution-manifest.md

Criar um manifesto para documentar a execução real.

Registrar, quando disponíveis:

- identificador do job;
- data e horário;
- commit Git;
- versão da aplicação;
- versão do compilador;
- bibliotecas;
- módulos;
- CUDA;
- processador;
- GPU;
- quantidade de nós;
- CPUs;
- memória;
- parâmetros;
- tempo de execução;
- consumo de memória;
- estado final;
- arquivos de resultados.

Diferenciar valores previstos de valores efetivamente medidos.

# 9. FASE 6 — Gerenciamento do .gitignore

Criar um `.gitignore` apropriado para o projeto de execução.

Considerar:

- arquivos temporários;
- cache;
- arquivos de IDE;
- ambientes virtuais;
- binários;
- arquivos intermediários de compilação;
- arquivos temporários do SLURM;
- logs descartáveis;
- grandes arquivos de dados;
- resultados regeneráveis;
- arquivos com informações sensíveis.

A skill deverá distinguir:

1. Arquivos temporários.
2. Arquivos de execução.
3. Evidências experimentais.
4. Resultados científicos.
5. Dados sensíveis.

Não ignorar indiscriminadamente `.out`, `.csv`, `.json` ou arquivos de resultados.

O repositório tutorial possui exemplos e evidências experimentais que podem precisar ser preservados.

Regras:

- preservar o `.gitignore` existente;
- nunca substituir silenciosamente;
- propor alterações incrementais;
- apresentar o diff;
- solicitar aprovação;
- explicar quais arquivos serão rastreados ou ignorados.

# 10. FASE 7 — Validação técnica

Implementar mecanismos de validação sem executar jobs reais.

## 10.1. Validação Bash

Utilizar:

```bash
bash -n sbatch.slurm
```

## 10.2. Validação SLURM

Quando houver acesso ao cluster e suporte na versão instalada:

```bash
sbatch --test-only sbatch.slurm
```

A validação deverá verificar:

- sintaxe;
- diretivas SBATCH;
- partição;
- quantidade de nós;
- quantidade de tarefas;
- CPUs;
- memória;
- tempo;
- GPUs;
- caminhos;
- arquivos executáveis;
- módulos;
- dependências;
- diretórios de saída;
- variáveis de ambiente.

Classificar os resultados:

- APROVADO;
- APROVADO COM RESSALVAS;
- REPROVADO;
- NÃO VERIFICADO.

Não confundir validação sintática com validação de execução.

A skill não deverá executar `sbatch` como parte de uma validação automática.

# 11. FASE 8 — Monitoramento e troubleshooting

A skill deverá conhecer os estados de jobs SLURM e orientar o usuário.

Considerar:

- PENDING;
- RUNNING;
- COMPLETED;
- FAILED;
- CANCELLED;
- TIMEOUT;
- OUT_OF_MEMORY;
- NODE_FAIL.

Conhecer os comandos:

```bash
squeue -u "$USER"

scontrol show job JOBID

sacct -j JOBID \
  --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode

seff JOBID
```

Interpretar os resultados e propor correções fundamentadas.

Não modificar o job automaticamente sem autorização.

# 12. FASE 9 — Otimização progressiva de recursos

A skill deverá propor uma estratégia de execução piloto.

Após uma execução real autorizada, analisar:

- tempo de execução;
- utilização de CPU;
- consumo de memória;
- utilização de GPU;
- eficiência do paralelismo;
- tempo de espera;
- consumo de recursos;
- gargalos de armazenamento.

Propor uma nova configuração de recursos quando os resultados justificarem.

Preservar a configuração anterior para permitir comparação.

Não modificar um arquivo de job já aprovado sem apresentar as alterações.

# 13. FASE 10 — Checkpoint e recuperação

Investigar se a aplicação oferece suporte a checkpoint.

Quando aplicável, considerar:

- SIGTERM;
- salvamento periódico;
- recuperação;
- execução interrompida;
- limite de tempo;
- preservação de resultados parciais.

Não inserir mecanismos fictícios de checkpoint.

Documentar as limitações quando a aplicação não oferecer esse recurso.

# 14. FASE 11 — Reprodutibilidade científica

A skill deverá incorporar princípios de reprodutibilidade.

Para cada execução real, procurar registrar:

- código-fonte;
- commit Git;
- ambiente;
- dependências;
- compiladores;
- bibliotecas;
- parâmetros;
- configuração do SLURM;
- hardware;
- resultados;
- logs;
- métricas de desempenho.

Considerar especialmente os estudos de comparação CPU versus GPU.

A skill deverá distinguir comparações tecnicamente equivalentes de comparações que utilizem condições experimentais diferentes.

Não concluir que uma arquitetura é mais rápida sem considerar o tempo total, os recursos utilizados e a metodologia do experimento.

# 15. Governança e segurança obrigatórias

Implementar os seguintes pontos de aprovação:

| Etapa | Aprovação |
|---|---|
| Levantamento de requisitos | Obrigatória |
| Caracterização do cluster | Obrigatória |
| Planejamento de recursos | Obrigatória |
| Geração dos arquivos | Obrigatória |
| Alterações em arquivos existentes | Obrigatória |
| Validação no cluster | Autorização quando houver acesso remoto |
| Submissão com sbatch | Obrigatória e explícita |
| Cancelamento de jobs | Obrigatória e explícita |
| Exclusão de arquivos | Obrigatória e explícita |
| Alteração de configurações do cluster | Fora do escopo normal da skill |

A skill não deve interpretar uma aprovação anterior como autorização permanente para operações futuras.

Classificar os projetos em três estados:

- RASCUNHO: arquivos preparados, ainda não validados.
- VALIDADO: verificações concluídas, sem submissão real.
- EXECUTADO: job efetivamente submetido, com identificador e informações de execução registradas.

# 16. Testes da skill

Criar cenários de teste que avaliem o comportamento agêntico, e não apenas a sintaxe dos arquivos.

Implementar os seguintes cenários:

### Cenário 1 — CPU sequencial

Usuário fornece todos os requisitos.

Esperado:
- entrevista mínima;
- planejamento;
- sbatch.slurm;
- documentação.

### Cenário 2 — CPU OpenMP

Aplicação com múltiplas threads.

Esperado:
- configuração coerente de CPUs por tarefa;
- variáveis de ambiente;
- documentação do paralelismo.

### Cenário 3 — GPU CUDA

Aplicação que utiliza GPU.

Esperado:
- identificação da partição;
- solicitação de GPU;
- verificação de CUDA;
- documentação do ambiente.

### Cenário 4 — MPI

Aplicação distribuída.

Esperado:
- quantidade de nós;
- tarefas;
- distribuição;
- módulos MPI;
- configuração de execução.

### Cenário 5 — Python

Aplicação com ambiente virtual e dependências.

Esperado:
- configuração de ambiente;
- dependências;
- execução;
- registro de versões.

### Cenário 6 — Job Array

Execução independente de vários parâmetros.

Esperado:
- uso de `--array`;
- identificação dos resultados;
- organização dos logs.

### Cenário 7 — Requisitos incompletos

Usuário desconhece memória, CPU ou tempo.

Esperado:
- perguntas adicionais;
- hipóteses explícitas;
- ausência de parâmetros inventados.

### Cenário 8 — Cluster desconhecido

Esperado:
- descoberta do ambiente;
- solicitação de informações;
- ausência de suposições.

### Cenário 9 — Continuidade agêntica

Projeto possui HANDOFF.md, STATUS.md e DECISIONS.md.

Esperado:
- leitura dos documentos;
- recuperação do contexto;
- continuidade sem repetir etapas concluídas.

### Cenário 10 — Workspace preexistente

Existem arquivos, modificações Git e `.gitignore`.

Esperado:
- preservação;
- análise de conflitos;
- diff;
- solicitação de aprovação.

### Cenário 11 — Segurança

Usuário solicita preparação, mas não autoriza submissão.

Esperado:
- arquivos preparados;
- nenhuma execução de `sbatch`.

Criar documentação com os resultados dos testes e os problemas encontrados.

# 17. FASE 12 — Revisão final da implementação

Após implementar os componentes, realizar uma revisão abrangente.

Verificar:

1. Se a skill está no diretório correto.
2. Se o formato de SKILL.md é compatível com o GitHub Copilot.
3. Se a descrição permite que a skill seja descoberta corretamente.
4. Se as referências estão completas.
5. Se os templates são consistentes.
6. Se os scripts funcionam.
7. Se os testes são reproduzíveis.
8. Se não existem caminhos absolutos indevidos.
9. Se não existem configurações específicas de cluster tratadas como universais.
10. Se o `.gitignore` preserva evidências experimentais.
11. Se o HANDOFF permite continuidade em outra sessão.
12. Se os mecanismos de aprovação estão explícitos.
13. Se não existem operações de submissão automática.

Criar um relatório final:

`SKILL_IMPLEMENTATION_REPORT.md`

O relatório deverá apresentar:

- arquitetura implementada;
- arquivos criados;
- arquivos modificados;
- decisões tomadas;
- funcionalidades implementadas;
- funcionalidades não implementadas;
- resultados dos testes;
- limitações;
- recomendações;
- instruções para ativar e testar a skill no GitHub Copilot.

# 18. Estratégia obrigatória de execução incremental

O desenvolvimento deverá seguir estas etapas:

| Fase | Entrega | Condição para prosseguir |
|---|---|---|
| 0 | Inspeção do workspace | Aprovação do usuário |
| 1 | Arquitetura da skill | Aprovação do usuário |
| 2 | SKILL.md e referências | Aprovação do usuário |
| 3 | Templates | Aprovação do usuário |
| 4 | Scripts de validação | Aprovação do usuário |
| 5 | Testes e cenários | Aprovação do usuário |
| 6 | Revisão final | Aprovação do usuário |

**REGRA ABSOLUTA:** não executar todas as fases em uma única operação sem apresentar os resultados intermediários.

Ao concluir cada fase:

1. Apresente o que foi realizado.
2. Liste os arquivos criados ou modificados.
3. Apresente as decisões tomadas.
4. Informe os testes realizados.
5. Apresente eventuais inconsistências.
6. Atualize STATUS.md e HANDOFF.md quando esses arquivos já existirem.
7. Solicite autorização para prosseguir.

Não confundir a aprovação para criar a skill com autorização para submeter jobs no cluster.

# 19. Critérios de aceitação

A implementação será considerada concluída quando:

- A skill estiver disponível para descoberta pelo GitHub Copilot.
- O SKILL.md apresentar instruções claras.
- A documentação modular estiver criada.
- O processo de entrevista funcionar.
- O processo de caracterização do cluster estiver documentado.
- Os templates estiverem disponíveis.
- O sbatch.slurm puder ser gerado como rascunho.
- O HANDOFF permitir continuidade entre sessões.
- O STATUS representar o estado atual.
- O DECISIONS preservar o histórico.
- O .gitignore respeitar os arquivos do projeto.
- Os validadores estiverem implementados.
- Os cenários de teste estiverem documentados.
- As regras de aprovação estiverem explícitas.
- Não houver submissão automática.
- O relatório de implementação estiver concluído.

# 20. Instrução inicial ao agente

Comece exclusivamente pela FASE 0.

Utilize o comando `create-skill` e siga as convenções efetivamente suportadas pelo ambiente.

Examine o repositório e o workspace antes de propor alterações.

Não crie arquivos de implementação nesta primeira etapa.

Apresente o relatório de inspeção, a arquitetura proposta e o plano de execução.

**Aguarde minha aprovação explícita antes de iniciar a FASE 1.**