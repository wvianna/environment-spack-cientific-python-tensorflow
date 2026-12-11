# PROMPT — Criação de ambiente Spack com TensorFlow e estudo de caso CPU × GPU no HPC

Utilize a skill `spack-hpc-environment` para planejar e implementar um ambiente Python com TensorFlow no cluster HPC-IA, incluindo um estudo de caso didático para treinamento e validação de modelos de aprendizado de máquina.

O trabalho deve ser realizado no workspace atual, preservando os arquivos existentes e seguindo as regras de segurança, diagnóstico, planejamento, aprovação e documentação definidas pela skill.

## 1. Objetivos

1. Criar um ambiente Spack isolado para execução de aplicações Python com TensorFlow.
2. Configurar o TensorFlow para utilizar CPU e, quando houver compatibilidade, GPU NVIDIA.
3. Priorizar a execução no nó GPU do cluster.
4. Criar um estudo de caso simples e reproduzível que demonstre:
   - preparação dos dados;
   - criação de um modelo;
   - treinamento;
   - avaliação dos resultados;
   - inferência com dados não utilizados no treinamento;
   - comparação de desempenho entre CPU e GPU.
5. Produzir documentação didática, com diagramas Mermaid sempre que possível.
6. Criar scripts e jobs Slurm que permitam reproduzir os experimentos.

## 2. Diagnóstico obrigatório da infraestrutura

Antes de propor a instalação, utilize a skill para inspecionar o ambiente real.

Identifique, no mínimo:

- distribuição e versão do sistema operacional;
- arquitetura dos nós;
- versão do Spack e configuração dos repositórios;
- compiladores disponíveis;
- versões de Python disponíveis;
- pacotes e ambientes Spack existentes;
- bibliotecas CUDA disponíveis;
- versão e disponibilidade do driver NVIDIA;
- GPUs disponíveis e suas características;
- disponibilidade de cuDNN e demais dependências necessárias;
- partições, filas e recursos disponíveis no Slurm;
- espaço disponível nos sistemas de arquivos;
- conectividade com a Internet e possibilidade de download dos dados;
- diretórios compartilhados por NFS e permissões do usuário.

Considere como referência inicial a infraestrutura da Escola de Sagres:

- `bartolomeu-dias`: nó da partição CPU;
- `vasco-da-gama`: nó da partição CPU;
- `pedro-alvares-cabral`: nó da partição GPU, equipado com duas NVIDIA A2.

Esses nomes e características devem ser confirmados no ambiente real. Não presuma que os nomes das partições, configurações ou versões estejam corretos sem verificá-los.

## 3. Projeto do ambiente Spack

Proponha um ambiente Spack isolado para o projeto, preferencialmente dentro do workspace.

O ambiente deve contemplar:

- Python;
- TensorFlow;
- NumPy;
- Matplotlib;
- Pandas;
- Scikit-learn, se necessário;
- demais dependências estritamente necessárias ao estudo de caso.

Avalie a compatibilidade entre:

- versão do Python;
- versão do TensorFlow;
- versão do CUDA;
- versão do cuDNN;
- driver NVIDIA;
- arquitetura da GPU;
- sistema operacional e compiladores.

Não escolha versões arbitrariamente. Consulte as informações disponíveis no Spack e a documentação oficial do TensorFlow.

Avalie a melhor estratégia para disponibilizar o TensorFlow com suporte a GPU. Considere as particularidades da distribuição oficial do TensorFlow, suas dependências CUDA e as possibilidades de integração com Spack.

Se uma dependência institucional já estiver disponível, avalie sua utilização como pacote externo, sem modificar a instalação institucional.

Não altere o Spack global nem instale dependências globalmente.

O resultado deve ser um ambiente reproduzível, com `spack.yaml` e `spack.lock`, além de instruções claras de ativação.

Caso não seja possível obter uma combinação compatível, apresente as alternativas e suas limitações antes de prosseguir.

## 4. Estudo de caso: classificação de dígitos manuscritos com TensorFlow

Implemente um estudo de caso didático utilizando o conjunto de dados MNIST.

O objetivo será desenvolver uma rede neural capaz de reconhecer dígitos manuscritos de 0 a 9.

O exemplo deverá ser suficientemente simples para que um usuário iniciante compreenda o funcionamento básico do TensorFlow.

### 4.1. Dados

Utilize o conjunto MNIST, composto por imagens de dígitos manuscritos.

O projeto deverá:

- obter os dados de maneira reproduzível;
- verificar a disponibilidade local antes de tentar baixá-los;
- documentar a origem dos dados;
- manter os dados fora do controle de versão, quando apropriado;
- registrar a divisão entre treinamento, validação e teste;
- documentar a normalização e o pré-processamento.

Se o cluster não possuir acesso à Internet, apresente uma alternativa para disponibilizar os dados localmente.

### 4.2. Modelo

Implemente inicialmente uma rede neural simples utilizando TensorFlow/Keras.

Preferencialmente, utilize uma CNN pequena, com camadas convolucionais, pooling e camadas densas, para permitir demonstrar o uso de GPU.

O código deverá ser didático, organizado e comentado.

Evite arquiteturas complexas, modelos pré-treinados ou dependências desnecessárias.

### 4.3. Treinamento

Implemente um script de treinamento que permita configurar:

- número de épocas;
- tamanho do batch;
- taxa de aprendizado;
- semente aleatória;
- diretório de saída;
- dispositivo de execução;
- parâmetros adicionais relevantes.

Registre, por época:

- função de perda;
- acurácia de treinamento;
- função de perda na validação;
- acurácia na validação;
- tempo de execução.

Salve o modelo treinado e os históricos do treinamento.

### 4.4. Avaliação e inferência

Crie scripts independentes para:

- avaliar o modelo com o conjunto de teste;
- calcular a acurácia final;
- apresentar matriz de confusão;
- calcular métricas por classe, quando apropriado;
- realizar inferência com imagens individuais;
- apresentar exemplos de classificações corretas e incorretas.

A avaliação deverá utilizar dados que não participaram do treinamento.

O projeto deve demonstrar que a execução do treinamento não é, por si só, evidência suficiente da validade do modelo.

## 5. Experimentos comparativos: CPU × GPU

Implemente uma comparação entre três cenários, desde que os recursos disponíveis permitam:

| Experimento | Nó | Dispositivo TensorFlow |
|---|---|---|
| A | Partição CPU | CPU |
| B | Nó GPU | CPU |
| C | Nó GPU | GPU NVIDIA |

O experimento B é importante para comparar CPU e GPU mantendo o mesmo nó físico como referência.

O experimento A permite observar diferenças entre os recursos de CPU dos nós.

Os experimentos devem utilizar:

- o mesmo conjunto de dados;
- a mesma arquitetura;
- os mesmos parâmetros de treinamento;
- a mesma quantidade de épocas;
- a mesma estratégia de avaliação;
- sementes controladas;
- condições de execução documentadas.

Quando necessário, execute uma etapa de aquecimento (*warm-up*) antes da medição.

Considere o custo de inicialização do TensorFlow, compilação, transferência de dados e sincronização dos dispositivos. Não compare tempos medidos de maneiras diferentes.

Crie mecanismos para selecionar explicitamente CPU ou GPU.

No experimento de CPU, impeça que o TensorFlow utilize a GPU, inclusive quando executado no nó GPU.

No experimento de GPU, confirme que o TensorFlow reconhece e utiliza efetivamente a NVIDIA A2. Não considere suficiente apenas a existência de uma GPU no sistema.

Registre:

- nó utilizado;
- partição Slurm;
- dispositivo utilizado;
- modelo da GPU, quando aplicável;
- versões de TensorFlow, Python, CUDA e cuDNN;
- número de épocas;
- batch size;
- acurácia final;
- tempo total de treinamento;
- tempo médio por época;
- utilização e memória da GPU, quando disponíveis.

Calcule e apresente:

- speedup da GPU em relação à CPU;
- diferença percentual de tempo;
- comparação das métricas de qualidade dos modelos.

Utilize a fórmula:

`Speedup = Tempo_CPU / Tempo_GPU`

Não conclua que a GPU é sempre mais rápida. Explique que o resultado depende do tamanho do modelo, batch size, volume de dados, transferência de memória e características do hardware.

Se os experimentos não forem perfeitamente comparáveis, registre essa limitação.

## 6. Integração com Slurm

Crie scripts de submissão Slurm separados para os experimentos CPU e GPU.

Os scripts deverão:

- solicitar os recursos adequados;
- selecionar as partições e os nós conforme o diagnóstico;
- configurar o ambiente Spack;
- ativar o ambiente Python;
- configurar os dispositivos TensorFlow;
- criar diretórios de logs;
- registrar informações do ambiente;
- executar os scripts de treinamento;
- preservar os resultados.

Não invente nomes de partições, parâmetros ou diretivas Slurm. Utilize os valores efetivamente identificados na infraestrutura.

Não execute os experimentos em nós de gerenciamento.

Não submeta jobs reais sem a aprovação específica para essa etapa.

## 7. Estrutura sugerida do projeto

Organize os artefatos em uma estrutura semelhante à seguinte, adaptando-a ao workspace existente:

```text
tensorflow-hpc/
├── README.md
├── spack.yaml
├── spack.lock
├── configs/
│   └── mnist.yaml
├── data/
│   └── README.md
├── src/
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── model.py
│   └── utils.py
├── scripts/
│   ├── check_tensorflow.py
│   ├── check_gpu.py
│   ├── run_cpu.sh
│   ├── run_gpu.sh
│   └── compare_results.py
├── slurm/
│   ├── mnist_cpu.slurm
│   └── mnist_gpu.slurm
├── results/
│   └── README.md
├── docs/
│   ├── ARCHITECTURE.md
│   ├── SPACK-ENVIRONMENT.md
│   ├── TENSORFLOW-BASICS.md
│   ├── EXPERIMENTS.md
│   ├── RESULTS.md
│   └── TROUBLESHOOTING.md
└── tests/
    ├── test_data.py
    ├── test_model.py
    └── test_inference.py
```

Não sobrescreva arquivos existentes. Se já houver estrutura semelhante, avalie sua reutilização.

Os resultados experimentais devem ser armazenados em diretórios separados, identificando claramente o cenário CPU ou GPU.

## 8. Documentação e diagramas Mermaid

Documente o projeto em português, utilizando Markdown.

Inclua diagramas Mermaid sempre que forem úteis para explicar o funcionamento.

No mínimo, produza:

### 8.1. Arquitetura geral

Diagrama mostrando a relação entre usuário, workspace, Spack, Python, TensorFlow, Slurm, nós CPU e nó GPU.

### 8.2. Fluxo de treinamento

Diagrama mostrando:

1. carregamento dos dados;
2. pré-processamento;
3. construção do modelo;
4. treinamento;
5. validação;
6. salvamento do modelo.

### 8.3. Fluxo de execução CPU × GPU

Diagrama mostrando os três experimentos e a coleta de resultados.

### 8.4. Fluxo de avaliação

Diagrama mostrando como o modelo treinado é avaliado com dados de teste e como são geradas as métricas.

### 8.5. Fluxo operacional Slurm

Diagrama mostrando submissão, alocação de recursos, ativação do ambiente, execução e armazenamento dos resultados.

Os diagramas deverão ser coerentes com a implementação real, e não apenas ilustrativos.

## 9. Validação técnica

Implemente verificações automatizadas para confirmar:

1. Python executa corretamente no ambiente.
2. TensorFlow pode ser importado.
3. TensorFlow identifica os dispositivos disponíveis.
4. O treinamento de um modelo pequeno funciona em CPU.
5. O treinamento funciona na GPU, quando suportado.
6. A GPU é efetivamente utilizada durante o experimento.
7. O modelo pode ser salvo e carregado.
8. A inferência funciona.
9. As métricas de avaliação são produzidas.
10. Os resultados dos experimentos podem ser comparados.

Inclua um teste curto de sanidade (*smoke test*) para validar a instalação antes de executar o treinamento completo.

Não confunda detecção da GPU com execução efetiva de operações nela.

Se algum teste não puder ser executado por falta de recursos ou autorização, registre-o como pendente.

## 10. Relatórios e artefatos do estudo

Gere um relatório comparativo em Markdown e, se possível, gráficos utilizando Matplotlib.

Os gráficos devem incluir:

- evolução da função de perda;
- evolução da acurácia;
- tempo de treinamento por cenário;
- speedup CPU × GPU.

Inclua também uma tabela consolidada dos resultados.

Os relatórios devem ser gerados a partir dos dados efetivamente coletados. Não produza resultados fictícios ou estimativas apresentadas como medições.

Preserve os logs e os metadados necessários para reproduzir os experimentos.

## 11. Segurança e etapas de aprovação

Siga rigorosamente o processo de aprovação definido pela skill.

Divida o trabalho nas seguintes etapas:

**Etapa 1 — Diagnóstico e planejamento**
- Inspecionar o cluster e o Spack.
- Verificar a compatibilidade do TensorFlow com a GPU.
- Propor a arquitetura do ambiente.
- Apresentar a estrutura do estudo de caso.
- Apresentar os comandos e recursos que serão utilizados.

Aguarde minha aprovação.

**Etapa 2 — Preparação**
- Criar os arquivos do projeto.
- Criar a especificação do ambiente Spack.
- Preparar scripts, testes, documentação e jobs Slurm.
- Realizar validações estáticas e verificações que não alterem a infraestrutura.

Aguarde minha aprovação antes de concretizar ou instalar dependências.

**Etapa 3 — Instalação**
- Concretizar o ambiente.
- Instalar as dependências aprovadas.
- Configurar o ambiente Python.
- Executar os testes de importação e detecção de dispositivos.

Aguarde minha aprovação antes de iniciar experimentos que consumam recursos computacionais do cluster.

**Etapa 4 — Experimentos**
- Executar os testes de treinamento em CPU.
- Executar os testes de treinamento em GPU.
- Submeter os jobs Slurm aprovados.
- Coletar e analisar os resultados.

Aguarde minha aprovação antes de executar cada etapa operacional que exija nova alocação de recursos, conforme as regras da skill.

**Etapa 5 — Relatório e entrega**
- Consolidar resultados.
- Gerar gráficos.
- Atualizar a documentação.
- Produzir relatório de validação e comparação CPU × GPU.
- Elaborar HANDOFF com instruções para continuidade do projeto.

A aprovação de uma etapa não representa aprovação automática das etapas seguintes.

Não utilize `sudo`, não modifique configurações globais, drivers, CUDA institucional, Slurm, NFS ou instalações compartilhadas sem autorização específica.

Não execute compilação pesada no nó de gerenciamento.

## 12. Critérios de conclusão

O trabalho somente poderá ser declarado concluído quando houver evidências de:

- ambiente Spack reproduzível;
- TensorFlow funcional;
- detecção e utilização efetiva da GPU, se compatível;
- treinamento executado;
- avaliação independente do modelo;
- inferência funcional;
- resultados CPU e GPU coletados;
- comparação documentada;
- scripts Slurm testados;
- documentação e diagramas Mermaid;
- instruções para reprodução dos experimentos.

Ao final, apresente uma síntese contendo:

1. O que foi criado.
2. Como ativar o ambiente.
3. Como executar o treinamento em CPU.
4. Como executar o treinamento em GPU.
5. Como avaliar o modelo.
6. Como comparar os resultados.
7. Quais testes foram efetivamente executados.
8. Quais limitações ou pendências permaneceram.

Utilize os estados `CONCLUÍDO`, `EXECUTADO_NÃO_VALIDADO`, `PLANEJADO`, `BLOQUEADO` e `PENDENTE` para distinguir claramente o que foi implementado, testado e validado.

**Comece exclusivamente pela Etapa 1: diagnóstico e planejamento. Não instale pacotes, não altere o ambiente institucional e não submeta jobs neste primeiro momento.**