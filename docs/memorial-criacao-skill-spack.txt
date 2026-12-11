# Criação de Skill: Spack HPC Environment Manager

## 1. Papel e missão

Atue como engenheiro de software especializado em:

- High Performance Computing (HPC);
- Gerenciador de pacotes Spack;
- Linux e administração de ambientes científicos;
- Slurm Workload Manager;
- Compiladores e toolchains;
- Computação paralela e distribuída;
- CPU, GPU, CUDA, ROCm, MPI e OpenMP;
- Automação de infraestrutura;
- Desenvolvimento de Agent Skills e sistemas agênticos.

Sua missão é desenvolver, dentro do workspace atual, uma skill completa, reutilizável e documentada denominada:

**`spack-hpc-environment`**

Essa skill deverá permitir que um agente de IA compreenda as necessidades computacionais de um usuário, investigue uma infraestrutura HPC, identifique os pacotes necessários, planeje sua instalação, prepare ambientes Spack, compile aplicações, execute validações e documente integralmente o trabalho.

A skill também deverá permitir que outro agente, em uma sessão futura, continue o trabalho a partir do estado registrado, sem precisar repetir desnecessariamente as etapas anteriores.

**Importante:** nesta tarefa você está desenvolvendo a skill. Não está sendo solicitado que você prepare ou instale um ambiente Spack real no cluster.

---

## 2. Repositório de referência obrigatório

Utilize como principal referência:

https://github.com/wvianna/tutorial-spack-benchmarks-cpuXgpu

Faça uma inspeção cuidadosa do repositório, incluindo, quando disponíveis:

- `AGENTS.md`
- `README.md`
- `README-AGENTIC.md`
- `HANDOFF.md`
- `TUTORIAL-SPACK.md`
- `hpc-ia/spack.yaml`
- `hpc-ia/spack.lock`
- Diretório `scripts/`
- Diretório `jobs/`
- Diretório `docs/`
- Arquivos de configuração e exemplos de compilação.

Examine também as convenções existentes no workspace atual e preserve sua organização.

O repositório é uma referência de boas práticas e de um caso real de utilização do Spack em infraestrutura HPC. Não considere que todas as suas particularidades devem ser reproduzidas em outros clusters.

Utilize também as fontes oficiais:

- https://github.com/spack/spack
- https://spack.readthedocs.io/
- https://spack-tutorial.readthedocs.io/
- https://agentskills.io/

Não invente funcionalidades, parâmetros, versões ou comandos do Spack. Consulte a documentação correspondente à versão efetivamente identificada.

Se não houver acesso à Internet, investigue os recursos disponíveis localmente e documente as limitações. Não simule pesquisas que não foram realizadas.

---

## 3. Estrutura da skill

Crie a skill no local:

`.agents/skills/spack-hpc-environment/`

Respeite a convenção de skills já existente no workspace. Se houver estrutura equivalente já adotada, preserve-a.

A estrutura proposta é:

```text
.agents/
└── skills/
    └── spack-hpc-environment/
        ├── SKILL.md
        │
        ├── references/
        │   ├── spack-best-practices.md
        │   ├── package-discovery.md
        │   ├── environment-management.md
        │   ├── compilers-and-variants.md
        │   ├── mpi-openmp-cuda.md
        │   ├── slurm-integration.md
        │   ├── reproducibility.md
        │   ├── security-and-approval.md
        │   ├── validation-strategies.md
        │   └── handoff-protocol.md
        │
        ├── templates/
        │   ├── spack.yaml
        │   ├── PROJECT-STATUS.md
        │   ├── HANDOFF.md
        │   ├── README.md
        │   ├── .gitignore
        │   ├── VALIDATION-REPORT.md
        │   ├── INSTALLATION-LOG.md
        │   └── CLUSTER-INVENTORY.md
        │
        ├── scripts/
        │   ├── inspect-spack.sh
        │   ├── inspect-hpc.sh
        │   ├── validate-environment.sh
        │   └── generate-report.sh
        │
        └── profiles/
            ├── generic-hpc.md
            └── escola-de-sagres.md
```

Você poderá acrescentar arquivos se identificar necessidades adicionais.

Não crie arquivos desnecessários apenas para preencher a estrutura.

O arquivo `SKILL.md` deve ser o ponto de entrada e conter as instruções operacionais principais. As referências deverão ser carregadas sob demanda, conforme a tarefa.

Garanta que o frontmatter e a estrutura estejam em conformidade com a especificação Agent Skills e com o suporte do GitHub Copilot utilizado no projeto.

---

## 4. Princípio central: gerenciamento declarativo de ambientes

A skill deverá adotar três conceitos fundamentais:

### 4.1 Desired State

Representa o ambiente que o usuário deseja obter.

Exemplos:

- Aplicação científica a executar;
- Bibliotecas necessárias;
- Linguagens;
- Versões;
- Compiladores;
- Dependências;
- Necessidades de CPU e GPU;
- Estratégia de paralelismo;
- Requisitos de desempenho.

### 4.2 Observed State

Representa o estado real da infraestrutura.

Exemplos:

- Pacotes já instalados;
- Compiladores disponíveis;
- Bibliotecas existentes;
- Dependências externas;
- Arquiteturas;
- Recursos de hardware;
- Configuração Spack;
- Recursos Slurm.

### 4.3 Reconciliation Plan

Representa o conjunto de ações necessárias para transformar o estado observado no estado desejado.

O agente deverá:

1. Comparar os dois estados.
2. Identificar o que já está disponível.
3. Identificar incompatibilidades.
4. Identificar dependências ausentes.
5. Propor soluções.
6. Estimar os impactos.
7. Solicitar aprovação.
8. Executar as operações aprovadas.
9. Validar o resultado.

A prioridade deverá ser:

1. Reutilizar instalações existentes e compatíveis.
2. Utilizar pacotes externos já disponíveis.
3. Reutilizar build caches, quando disponíveis e confiáveis.
4. Compilar e instalar somente o que realmente estiver faltando.

Evite instalações redundantes.

---

## 5. Entrevista progressiva com o usuário

A skill deverá começar identificando o objetivo do projeto.

Pergunta inicial sugerida:

"O que você pretende desenvolver ou executar neste ambiente HPC? Descreva o projeto, o tipo de processamento esperado e, caso já conheça, os pacotes ou bibliotecas necessários."

Não apresente um questionário extenso logo na primeira interação.

Faça perguntas progressivamente, conforme as respostas e as informações descobertas.

Investigue as seguintes categorias:

### Objetivo científico ou computacional

- Simulação numérica;
- Inteligência artificial;
- Aprendizado de máquina;
- Processamento de imagens;
- Computação científica;
- Álgebra linear;
- Dinâmica molecular;
- Processamento de dados;
- Aplicações próprias.

### Linguagens

- C;
- C++;
- Fortran;
- Python;
- Julia;
- Rust;
- Outras.

### Bibliotecas

Exemplos:

- NumPy;
- SciPy;
- PyTorch;
- TensorFlow;
- HDF5;
- OpenBLAS;
- LAPACK;
- FFTW;
- Eigen;
- PETSc;
- Trilinos;
- OpenMPI;
- MPICH.

Não limite a investigação a essa lista.

### Paralelismo e aceleradores

- OpenMP;
- MPI;
- CUDA;
- ROCm;
- HIP;
- OpenACC;
- SYCL;
- Computação multi-GPU;
- Computação distribuída entre nós.

### Infraestrutura

- CPU;
- GPU;
- Memória;
- Armazenamento;
- Sistema operacional;
- Compiladores;
- Slurm;
- Rede;
- NFS;
- Acesso à Internet;
- Restrições de permissões.

### Reprodutibilidade

Pergunte se o ambiente deverá:

- Ser reproduzível pelo próprio usuário;
- Ser compartilhado com outros usuários;
- Ser versionado no Git;
- Ser reconstruído em outro cluster;
- Ser utilizado por diferentes agentes de IA.

**Requisito fundamental:** o usuário não precisa conhecer os nomes dos pacotes. A skill deve traduzir necessidades funcionais em dependências técnicas e apresentar uma proposta fundamentada.

---

## 6. Diagnóstico da infraestrutura HPC

Antes de instalar qualquer pacote, execute um inventário somente leitura.

Investigue:

### Sistema operacional

- Distribuição;
- Versão;
- Kernel;
- Arquitetura;
- Bibliotecas do sistema.

### Hardware

- Processadores;
- Número de núcleos;
- Threads;
- Memória;
- GPUs;
- Modelos e capacidades das GPUs;
- Recursos disponíveis por nó.

### Spack

- Versão;
- Localização;
- Repositórios;
- Configurações;
- Compiladores;
- Pacotes instalados;
- Ambientes existentes;
- Árvore de instalação;
- Dependências externas;
- Build caches;
- Sistema de módulos.

### Compiladores

- GCC;
- Clang;
- Intel oneAPI;
- NVHPC;
- Outros disponíveis.

Identifique versões, caminhos e compatibilidade.

### GPU

- NVIDIA;
- AMD;
- CUDA;
- ROCm;
- Driver;
- Compute Capability;
- Ferramentas de compilação.

### Slurm

- Versão;
- Partições;
- Nós;
- Recursos;
- GPUs;
- Configurações relevantes para submissão de jobs.

### Armazenamento e conectividade

- Espaço disponível;
- Diretórios compartilhados;
- Permissões;
- NFS;
- Acesso à Internet;
- Possibilidade de download de fontes;
- Possibilidade de compilar nos nós.

Não execute operações pesadas no nó de gerenciamento.

Produza um inventário documentado em `CLUSTER-INVENTORY.md`.

---

## 7. Descoberta e pesquisa de pacotes

A skill deverá pesquisar no repositório oficial do Spack:

https://github.com/spack/spack

Para cada pacote solicitado ou identificado, investigar:

1. Existência do pacote.
2. Versões disponíveis.
3. Variantes.
4. Dependências.
5. Dependências transitivas.
6. Compiladores compatíveis.
7. Arquiteturas suportadas.
8. Suporte a CPU e GPU.
9. Suporte a MPI e OpenMP.
10. Dependências externas.
11. Compatibilidade com o sistema operacional.
12. Restrições conhecidas.

Consulte os arquivos `package.py`, documentação oficial e histórico pertinente quando necessário.

Verifique se o pacote pode ser utilizado como dependência externa em vez de recompilado.

Produza uma tabela de análise:

| Pacote | Versão | Variante | Dependências | Disponibilidade | Ação proposta |
|---|---|---|---|---|---|

Diferencie claramente:

- Informação confirmada;
- Informação inferida;
- Informação não verificada.

Não invente compatibilidades.

---

## 8. Planejamento e resolução de dependências

Antes de instalar qualquer pacote, a skill deverá apresentar um plano.

O planejamento deve incluir:

- Objetivo;
- Pacotes desejados;
- Especificações Spack;
- Versões;
- Variantes;
- Compiladores;
- Dependências transitivas;
- Dependências externas;
- Arquitetura de destino;
- Recursos necessários;
- Estimativa de esforço de compilação, quando possível;
- Espaço de armazenamento estimado, quando possível;
- Riscos;
- Conflitos;
- Estratégias alternativas.

Utilize ambientes Spack e arquivos declarativos.

Arquivos fundamentais:

- `spack.yaml`;
- `spack.lock`.

A skill deverá compreender a diferença entre:

- Criação do ambiente;
- Concretização;
- Instalação;
- Ativação;
- Utilização.

Não confunda `spack concretize` com instalação.

O ambiente deverá ser construído incrementalmente quando apropriado.

Não atualize ou reconcretize indiscriminadamente ambientes existentes.

---

## 9. Sistema obrigatório de aprovações

Este é um dos requisitos mais importantes da skill.

O agente deverá possuir autonomia para investigar, analisar, pesquisar e elaborar propostas.

Entretanto, operações que alterem o ambiente deverão passar por aprovação explícita.

### Etapas de aprovação

**Aprovação 1 — Planejamento**

Apresentar:

- Diagnóstico;
- Pacotes;
- Dependências;
- Especificações;
- Estratégia;
- Riscos;
- Recursos necessários.

Solicitar autorização para iniciar a preparação do ambiente.

**Aprovação 2 — Preparação e concretização**

Apresentar:

- Arquivos que serão criados ou modificados;
- Especificações;
- Resultado esperado da concretização;
- Dependências resolvidas;
- Possíveis conflitos.

Solicitar autorização para prosseguir.

**Aprovação 3 — Instalação e compilação**

Apresentar:

- Pacotes que serão instalados;
- Compiladores;
- Dependências;
- Estimativa de recursos;
- Diretórios de instalação;
- Impactos sobre o ambiente.

Solicitar autorização antes de iniciar as instalações.

**Aprovação 4 — Validação operacional**

Apresentar:

- Testes propostos;
- Recursos computacionais necessários;
- Jobs Slurm que serão submetidos;
- Tempo estimado;
- Consumo potencial de recursos.

Solicitar autorização para executar os testes que utilizem recursos do cluster.

**Aprovação 5 — Alterações adicionais**

Qualquer operação não prevista no plano aprovado deverá ser interrompida e submetida a nova aprovação.

### Regras obrigatórias

- Uma aprovação não autoriza automaticamente as etapas seguintes.
- Não interpretar silêncio como aprovação.
- Não presumir autorização por causa de aprovações anteriores.
- Apresentar os comandos e os arquivos afetados.
- Informar riscos e possíveis efeitos colaterais.
- Não executar operações destrutivas sem autorização específica.
- Registrar as aprovações e decisões no histórico do projeto.

A autorização deverá ser clara e específica.

---

## 10. Segurança e preservação da infraestrutura

A skill deverá obedecer às seguintes regras:

1. Não utilizar `sudo` sem autorização específica.
2. Não modificar a instalação institucional do Spack.
3. Não modificar configurações globais do cluster.
4. Não instalar ou atualizar drivers de GPU sem autorização específica.
5. Não modificar CUDA institucional sem autorização específica.
6. Não alterar Slurm.
7. Não modificar NFS.
8. Não alterar rede.
9. Não remover pacotes existentes.
10. Não sobrescrever configurações sem backup e aprovação.
11. Não realizar instalações globais por padrão.
12. Não executar compilações pesadas no nó de gerenciamento.
13. Não executar benchmarks pesados sem autorização.
14. Não submeter jobs de alto consumo sem aprovação.
15. Não modificar arquivos fora do workspace ou dos diretórios previamente autorizados.

A preferência deverá ser sempre por instalações isoladas e controladas no espaço do usuário ou do projeto.

---

## 11. Construção e instalação dos ambientes

A skill deverá implementar boas práticas para:

- Criação de ambientes Spack;
- Especificação de pacotes;
- Resolução de dependências;
- Configuração de compiladores;
- Configuração de variantes;
- Pacotes externos;
- Reutilização de instalações;
- Build caches;
- Instalação;
- Ativação;
- Views;
- Integração com módulos;
- Compilação de aplicações.

Deverá considerar as particularidades de:

### CPU

- Arquitetura;
- Instruções SIMD;
- AVX;
- AVX2;
- AVX-512;
- OpenMP;
- BLAS;
- LAPACK.

### GPU NVIDIA

- CUDA;
- Compute Capability;
- Driver;
- NVCC;
- Bibliotecas CUDA;
- CuBLAS;
- Compatibilidade de versões.

### GPU AMD

- ROCm;
- HIP;
- Compiladores;
- Bibliotecas disponíveis.

### Computação distribuída

- MPI;
- OpenMPI;
- MPICH;
- Comunicação entre nós;
- Integração com Slurm.

Não imponha tecnologias que não sejam necessárias ao projeto.

---

## 12. Integração com Slurm

A skill deverá conhecer a integração entre ambientes Spack e jobs Slurm.

Deverá ser capaz de:

- Preparar scripts de submissão;
- Ativar ambientes nos jobs;
- Identificar os recursos solicitados;
- Configurar variáveis de ambiente;
- Preparar compilação e execução;
- Identificar restrições de partições;
- Utilizar corretamente CPU e GPU;
- Registrar resultados.

Deverá considerar:

- `sbatch`;
- `srun`;
- `squeue`;
- `sinfo`;
- Variáveis de ambiente Slurm;
- Recursos de CPU;
- Recursos de memória;
- GPUs;
- Partições;
- Tempo de execução.

Não submeter jobs sem aprovação específica.

Não executar comandos que possam provocar bootstrap, downloads ou operações inesperadas nos nós de cálculo.

---

## 13. Validação funcional

A instalação de um pacote não significa que ele esteja funcionando corretamente.

A skill deverá produzir testes compatíveis com os pacotes instalados.

Exemplos:

| Tecnologia | Validação |
|---|---|
| C/C++ | Compilar e executar programa simples |
| Fortran | Compilar e executar programa de teste |
| Python | Importar bibliotecas |
| MPI | Executar teste distribuído |
| OpenMP | Executar programa paralelo |
| CUDA | Compilar e executar kernel |
| ROCm | Executar teste HIP |
| BLAS | Executar operação matricial |
| HDF5 | Criar e ler arquivo |
| PyTorch | Executar operação tensorial |

Para cada teste, registrar:

- Objetivo;
- Comando;
- Ambiente;
- Data;
- Resultado;
- Código de retorno;
- Logs;
- Observações.

Classifique os resultados como:

- Aprovado;
- Reprovado;
- Não executado;
- Inconclusivo.

Produza `VALIDATION-REPORT.md`.

---

## 14. Reprodutibilidade

Todo ambiente deverá ser documentado de maneira que possa ser reconstruído.

Priorize:

- `spack.yaml`;
- `spack.lock`;
- Versão do Spack;
- Compiladores;
- Variantes;
- Dependências externas;
- Arquitetura;
- Sistema operacional;
- Configurações relevantes.

Diferencie:

- Reprodutibilidade na mesma infraestrutura;
- Reprodutibilidade em outra infraestrutura;
- Portabilidade entre arquiteturas.

Não prometa reconstrução idêntica quando houver dependências externas específicas, drivers, bibliotecas institucionais ou recursos não versionados.

---

## 15. Documentação produzida por projeto

Cada projeto preparado pela skill deverá possuir documentação própria.

### README.md

Deverá apresentar:

- Objetivo;
- Descrição do ambiente;
- Requisitos;
- Como ativar o ambiente;
- Como utilizar os pacotes;
- Como compilar aplicações;
- Como executar;
- Como reproduzir.

### PROJECT-STATUS.md

Deverá registrar:

- Objetivo original;
- Requisitos;
- Estado desejado;
- Estado observado;
- Estado atual;
- Pacotes instalados;
- Pacotes pendentes;
- Decisões técnicas;
- Problemas;
- Próximas etapas.

### CLUSTER-INVENTORY.md

Deverá documentar o inventário realizado.

### INSTALLATION-LOG.md

Deverá registrar:

- Operações realizadas;
- Comandos;
- Pacotes;
- Versões;
- Compiladores;
- Resultados;
- Aprovações;
- Erros;
- Soluções.

### VALIDATION-REPORT.md

Deverá documentar os testes e seus resultados.

### HANDOFF.md

Deverá permitir que outro agente continue o trabalho.

---

## 16. Protocolo de handoff entre agentes

O arquivo `HANDOFF.md` é obrigatório.

Ele deverá conter:

1. Identificação do projeto.
2. Objetivo do usuário.
3. Requisitos originais.
4. Arquitetura da infraestrutura.
5. Inventário realizado.
6. Estado do Spack.
7. Especificações do ambiente.
8. Pacotes solicitados.
9. Pacotes instalados.
10. Pacotes externos reutilizados.
11. Versões e dependências.
12. Arquivos criados.
13. Arquivos modificados.
14. Comandos executados.
15. Aprovações recebidas.
16. Testes realizados.
17. Resultados.
18. Problemas encontrados.
19. Soluções adotadas.
20. Pendências.
21. Restrições.
22. Próximas ações recomendadas.

### Classificação obrigatória

Cada tarefa deverá ser classificada como:

- `CONCLUÍDO`: executado e validado;
- `EXECUTADO_NÃO_VALIDADO`: executado, mas sem validação conclusiva;
- `PLANEJADO`: proposto, mas não executado;
- `BLOQUEADO`: depende de autorização ou intervenção externa;
- `PENDENTE`: aguardando continuidade.

O agente deverá atualizar o HANDOFF.md antes de encerrar uma sessão de trabalho ou interromper uma etapa importante.

O próximo agente deverá ler o HANDOFF.md e verificar o estado real antes de continuar.

Não deverá presumir que as informações registradas continuam válidas sem confirmação quando envolverem estado dinâmico da infraestrutura.

---

## 17. Política de versionamento Git

Crie um `.gitignore` adequado ao ambiente Spack e ao projeto científico.

Preserve no Git:

- `spack.yaml`;
- `spack.lock`;
- Documentação;
- Scripts;
- Código-fonte;
- Arquivos de configuração relevantes;
- HANDOFF.md.

Avalie o que deve ser ignorado:

- Builds;
- Caches;
- Logs temporários;
- Arquivos intermediários;
- Views locais;
- Ambientes virtuais;
- Resultados volumosos;
- Dados experimentais.

Não ignore indiscriminadamente resultados científicos que precisam ser preservados.

Não inclua:

- Senhas;
- Tokens;
- Credenciais;
- Chaves privadas;
- Dados pessoais;
- Arquivos de configuração contendo segredos.

O `.gitignore` deverá ser adaptado ao projeto e não simplesmente copiado de um modelo genérico.

---

## 18. Perfis de infraestrutura

Crie pelo menos dois perfis.

### 18.1 generic-hpc.md

Deverá conter recomendações gerais para clusters HPC.

Não pressupor:

- Distribuição Linux;
- Versão do Spack;
- Compiladores;
- Escalonador;
- GPU;
- Sistema de arquivos;
- Estrutura de diretórios.

Tudo deverá ser descoberto dinamicamente.

### 18.2 escola-de-sagres.md

Utilize o repositório de referência para documentar o perfil do cluster Escola de Sagres.

Considere como informações de referência, sempre sujeitas à confirmação no ambiente real:

- Escalonador Slurm;
- Partição CPU;
- Partição GPU;
- Nós `bartolomeu-dias`, `vasco-da-gama` e `pedro-alvares-cabral`;
- Duas GPUs NVIDIA A2 no nó GPU;
- Spack institucional em `/opt/software/spack`;
- Instalação de pacotes na árvore do usuário;
- CUDA institucional como dependência externa.

Consulte os arquivos atuais do repositório antes de documentar versões, caminhos e configurações.

Não reproduza cegamente informações antigas.

Não altere a instalação institucional.

O perfil deverá funcionar como referência para o diagnóstico, não como substituto da inspeção real.

---

## 19. Scripts auxiliares

Crie scripts para facilitar as operações.

### inspect-spack.sh

Deverá identificar:

- Versão;
- Caminho;
- Repositórios;
- Compiladores;
- Pacotes instalados;
- Ambientes;
- Configurações relevantes.

### inspect-hpc.sh

Deverá identificar:

- Sistema operacional;
- Arquitetura;
- CPU;
- Memória;
- GPU;
- Slurm;
- Armazenamento;
- Rede e recursos disponíveis.

### validate-environment.sh

Deverá realizar verificações compatíveis com o ambiente e os pacotes presentes.

### generate-report.sh

Deverá auxiliar na geração dos relatórios.

### Requisitos dos scripts

- Shell seguro;
- Tratamento de erros;
- Verificação de comandos;
- Logs;
- Mensagens claras;
- Código de retorno apropriado;
- Compatibilidade com os recursos identificados.

Scripts de diagnóstico deverão ser somente leitura.

Scripts que alterem o ambiente deverão ser explicitamente identificados e depender de aprovação prévia.

Não implemente instalações automáticas escondidas dentro de scripts de diagnóstico.

---

## 20. Estratégia de otimização de compilação

A skill deverá avaliar:

- Reutilização de pacotes;
- Reutilização de dependências;
- Build caches;
- Compilação paralela;
- Limites de memória;
- Espaço em disco;
- Tempo de compilação;
- Dependências compartilhadas;
- Possibilidade de compilação fora dos nós de gerenciamento.

Evite recompilar pacotes já disponíveis em versões compatíveis.

Não execute compilações pesadas sem avaliar os recursos disponíveis.

---

## 21. Testes da própria skill

Antes de considerar a skill concluída, execute testes estruturais e funcionais que não alterem o cluster.

Inclua:

### Teste 1 — Estrutura

Verificar:

- Existência do SKILL.md;
- Frontmatter;
- Organização das referências;
- Templates;
- Scripts;
- Perfis.

### Teste 2 — Consistência documental

Verificar:

- Links;
- Referências;
- Instruções;
- Caminhos;
- Coerência entre documentos.

### Teste 3 — Scripts

Verificar sintaxe e comportamento dos scripts em modo seguro.

### Teste 4 — Fluxo de entrevista

Simular um usuário que deseja um ambiente Python científico.

### Teste 5 — Fluxo de planejamento

Simular um projeto que utiliza MPI e OpenMP.

### Teste 6 — Ambiente GPU

Simular um projeto que necessita CUDA.

### Teste 7 — Aprovações

Verificar se o agente interrompe corretamente as operações quando não existe autorização.

### Teste 8 — Interrupção e retomada

Simular interrupção após a concretização e verificar se o HANDOFF.md permite continuar corretamente.

### Teste 9 — Reprodutibilidade

Verificar se os arquivos gerados descrevem adequadamente o ambiente.

### Teste 10 — Git

Verificar se o `.gitignore` preserva os arquivos necessários.

Não instale pacotes reais no cluster durante a criação e validação da skill.

Não execute jobs Slurm reais.

---

## 22. Regras de desenvolvimento no workspace

Antes de começar:

1. Inspecione o workspace.
2. Identifique as skills existentes.
3. Identifique convenções e instruções dos agentes.
4. Examine o repositório de referência.
5. Identifique arquivos que poderão ser reutilizados.
6. Apresente uma proposta de estrutura.

Desenvolva incrementalmente.

Não sobrescreva arquivos existentes sem examiná-los.

Não remova funcionalidades existentes.

Não altere configurações globais do VS Code.

Não faça modificações no cluster.

Utilize `git diff` para revisar as mudanças.

Preserve o trabalho já realizado no workspace.

---

## 23. Critérios de conclusão

A skill somente poderá ser considerada criada quando:

- [ ] A estrutura estiver completa;
- [ ] O SKILL.md estiver funcional e bem documentado;
- [ ] A entrevista progressiva estiver definida;
- [ ] O diagnóstico somente leitura estiver implementado;
- [ ] A descoberta de pacotes estiver documentada;
- [ ] O planejamento declarativo estiver definido;
- [ ] O sistema de aprovações estiver implementado nas instruções;
- [ ] As regras de segurança estiverem definidas;
- [ ] Os procedimentos de instalação estiverem documentados;
- [ ] A integração com Slurm estiver documentada;
- [ ] Os testes funcionais estiverem previstos;
- [ ] A reprodutibilidade estiver contemplada;
- [ ] Os templates estiverem criados;
- [ ] O HANDOFF.md estiver estruturado;
- [ ] O `.gitignore` estiver preparado;
- [ ] Os perfis de infraestrutura estiverem criados;
- [ ] Os scripts auxiliares estiverem criados;
- [ ] Os testes da própria skill estiverem executados;
- [ ] As limitações estiverem documentadas.

---

## 24. Relatório final da criação

Ao concluir, apresente um relatório contendo:

1. Estrutura de diretórios criada.
2. Arquivos criados.
3. Arquivos reutilizados.
4. Funcionalidades implementadas.
5. Referências técnicas consultadas.
6. Testes executados.
7. Resultados dos testes.
8. Problemas encontrados.
9. Limitações.
10. Pendências.
11. Instruções para utilizar a skill no GitHub Copilot Chat.
12. Roteiro sugerido para os primeiros testes no cluster Escola de Sagres.

**Não declare um teste como aprovado se ele não tiver sido efetivamente executado.**

**Não declare uma funcionalidade como implementada se ela existir apenas como recomendação documental.**

O objetivo é entregar uma skill funcional, modular, segura, reutilizável e preparada para testes reais posteriores.

Priorize qualidade técnica, rastreabilidade, reprodutibilidade e continuidade do trabalho entre agentes.