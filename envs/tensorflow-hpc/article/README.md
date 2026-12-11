# Artigo científico — ambiente Spack + TensorFlow (CPU × GPU)

Artigo em LaTeX que documenta a construção do ambiente reproduzível e a
comparação controlada de desempenho entre CPU e GPU no cluster Escola de Sagres.

- **Autor:** William da Silva Vianna
- **Título:** Ambiente Spack reproduzível com TensorFlow para comparação
  controlada de desempenho entre CPU e GPU em cluster HPC
- **PDF:** `build/main.pdf` (21 páginas, **versionado no Git**)

## Estrutura

```text
article/
├── main.tex               # preâmbulo, título, resumo, diagramas de estilo
├── references.bib         # 11 referências
├── sections/
│   ├── introduction.tex   # contexto, problema, lacuna, contribuições
│   ├── literature.tex     # Spack, TensorFlow, benchmarks de ML
│   ├── methodology.tex    # infraestrutura, ambiente, skill, protocolo
│   ├── results.tex        # validação, tempos, speedup, qualidade, épocas
│   ├── discussion.tex     # interpretação, falhas corrigidas, limitações
│   └── conclusion.tex     # síntese e trabalhos futuros
├── figures/
│   ├── fig-tempo.png      # mediana + desvio padrão por cenário
│   ├── fig-rep.png        # repetições individuais (escala log)
│   ├── fig-speedup.png    # speedup com IC 95%
│   ├── fig-loss.png       # curvas de perda
│   ├── fig-acc.png        # curvas de acurácia
│   └── fig-confusao.png   # matriz de confusão (cenário GPU)
├── build/                 # main.pdf (versionado) + temporários (ignorados)
└── README.md
```

Todas as figuras raster são **geradas pelo próprio projeto**, a partir dos
`metadata.json` e `metrics.json` das execuções reais
(`scripts/compare_results.py` e `src/evaluate.py`). Nenhuma foi desenhada à mão.

## Diagramas

Os três diagramas vetoriais são escritos em TikZ dentro de `sections/methodology.tex`:

| Figura | Conteúdo |
|---|---|
| `fig:arquitetura` | camadas Spack → view → venv → TensorFlow, e os três cenários |
| `fig:fluxo` | sequência de uma repetição medida (aquecimento, medição, agregação) |
| `fig:slurm` | operação: login → Slurm → nó → resultados |

A especificação da skill `artigo-cientifico-latex` recomenda TikZ/PGFPlots para
diagramas em artigos; Mermaid fica reservado à documentação do projeto.

## Compilação

O cluster **não possui** os pacotes `texlive-lang-portuguese` (sem
`brazil.ldf`), `multirow`, `pgfplots` nem as fontes T1 (`ec`). O preâmbulo foi
escrito para funcionar nesse ambiente:

- `iftex` escolhe `fontspec` (LuaLaTeX/XeLaTeX) ou `inputenc` (pdfLaTeX);
- `babel` não é carregado; a hifenização do português é suprida por lista
  explícita em `\hyphenation` e por `\emergencystretch`;
- diagramas usam apenas TikZ, sem `pgfplots`.

Comando usado (funciona neste ambiente):

```bash
cd envs/tensorflow-hpc/article
latexmk -pdf -pdflatex=lualatex -interaction=nonstopmode -outdir=build main.tex
```

Compilação manual equivalente:

```bash
lualatex -interaction=nonstopmode -output-directory=build main.tex
bibtex build/main
lualatex -interaction=nonstopmode -output-directory=build main.tex
lualatex -interaction=nonstopmode -output-directory=build main.tex
```

Em uma instalação TeX completa (com `texlive-lang-portuguese`), pdfLaTeX também
funciona; para reabilitar o `babel`, basta acrescentar
`\usepackage[brazil]{babel}` ao preâmbulo.

## Estado da compilação

| Item | Resultado |
|---|---|
| Erros | 0 |
| Referências cruzadas indefinidas | 0 |
| Citações indefinidas | 0 |
| Entradas na bibliografia | 11 |
| Páginas | 21 |
| Overfull hbox | 1 residual de 0,71 pt (imperceptível) |
| PDF no Git | sim — `build/main.pdf` |

### Por que o PDF é versionado

O PDF compilado é o **entregável legível** do artigo. Versioná-lo permite que
qualquer pessoa leia o documento sem precisar de uma instalação LaTeX — que,
neste cluster, é incompleta (sem `brazil.ldf`, `multirow`, `pgfplots` e sem as
fontes T1).

Os artefatos intermediários (`.aux`, `.log`, `.bbl`, `.fls`, `.fdb_latexmk`)
continuam ignorados: são derivados e poluem o histórico. A regra usa
`build/*` em vez de `build/` porque o Git não reinclui arquivo dentro de um
diretório excluído:

```gitignore
build/*
!build/main.pdf
```

Ao alterar qualquer `.tex` ou `.bib`, recompile antes de commitar, para que o
PDF versionado não fique defasado:

```bash
latexmk -pdf -pdflatex=lualatex -interaction=nonstopmode -outdir=build main.tex
```

## Integridade dos dados

Todos os números do artigo vêm de artefatos versionados no projeto:

| Afirmação no artigo | Origem |
|---|---|
| tempos, medianas, $s$, CV, IC 95% | `results/COMPARISON.md`, `results/comparison/summary.json` |
| speedup e propagação de incerteza | `scripts/compare_results.py` aplicado aos `metadata.json` |
| acurácia, macro-F1, erros | `results/*/metrics.json` |
| uso efetivo da GPU (92%, 336 MB) | `results/c-job27273/check_gpu.json` |
| infraestrutura e versões | `CLUSTER-INVENTORY.md` |
| fases e artefatos da skill | `INSTALLATION-LOG.md`, `PROJECT-STATUS.md` |

Nenhum valor foi estimado, arredondado para "números redondos" ou preenchido por
suposição. As limitações metodológicas estão declaradas na
Seção~5.5 do artigo e em `docs/EXPERIMENTS.md` §10.

## Referências

O arquivo `references.bib` contém 11 entradas. As de maior peso conceitual:

- `gamblin2015spack` — gerenciador de pacotes Spack;
- `abadi2016tensorflow` — TensorFlow;
- `yoo2003slurm` — Slurm;
- `lecun1998mnist` / `lecun2015deep` — conjunto de dados e aprendizado profundo;
- `coates2013cots` / `krizhevsky2012imagenet` — aceleradores em aprendizado profundo;
- `coleman2019dawnbench` — integridade de benchmarks de ML;
- `montgomery2018applied` — base estatística.

Todas foram conferidas quanto a autoria, veículo e ano. Dois DOIs de conferência
(`gamblin2015spack`, `yoo2003slurm`) são os publicados pelas respectivas
editoras; os demais itens são identificáveis por título e veículo.
