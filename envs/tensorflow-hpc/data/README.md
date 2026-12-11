# Dados — MNIST

## Regra de ouro deste cluster

> **Somente `mgt1` (nó de gerenciamento) tem acesso à Internet.**
> `bartolomeu-dias`, `vasco-da-gama` e `pedro-alvares-cabral` **não** têm.

Consequência prática: **todo download acontece no nó de login, antes de
qualquer `sbatch`**. Os jobs Slurm apenas leem o arquivo pronto.

```
mgt1 (Internet)                    /home (NFS)                 nós de cálculo
────────────────                   ───────────                 ───────────────
prepare_data.py  ──baixa uma vez──▶ data/mnist.npz ──leitura──▶ train.py
                                     (11 MB)                    (sem rede)
```

## Arquivos

| Arquivo | Origem | Versionado? |
|---|---|---|
| `mnist.npz` | gerado por `scripts/prepare_data.py` | **não** (`.gitignore`) |
| `raw/mnist.npz` | download bruto do Keras, com SHA-256 verificado | **não** |
| `metadata.json` | proveniência, divisão, checksum | **não** (regenerável) |
| `README.md` | este arquivo | sim |

O dataset não é versionado por tamanho e por ser reproduzível a partir da URL
oficial + checksum registrado. A reprodutibilidade vem do par
`source_url` + `raw_sha256` gravados em `metadata.json`, não do binário.

## Como preparar (no nó de login)

```bash
cd ~/spack/env-skill/envs/tensorflow-hpc
source scripts/env-common.sh          # ou: export PATH=$PWD/venv/bin:$PATH
python scripts/prepare_data.py --data-dir data
```

Saída esperada:

```text
[data] baixando https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
[data] sha256 = 731c5ac6...b673d1
[data] train=50000 val=10000 test=10000 -> .../data/mnist.npz
```

## Proveniência

| Item | Valor |
|---|---|
| Dataset | MNIST (LeCun, Cortes & Burges) |
| Distribuição | `tf-keras-datasets`, espelho oficial do TensorFlow |
| URL | `https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz` |
| SHA-256 esperado | `731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1` |
| Total | 70 000 imagens 28×28 em escala de cinza, 10 classes |

O hash é verificado a cada preparação. Um arquivo divergente aborta o script:
um dataset diferente tornaria a comparação CPU × GPU inválida.

## Divisão e pré-processamento

| Split | Amostras | Uso |
|---|---|---|
| `train` | 50 000 | ajuste dos pesos |
| `val` | 10 000 | monitoramento época a época (`validation_data`) |
| `test` | 10 000 | **avaliação final, intocado no treino** |

- O conjunto original de treino (60 000) é embaralhado com semente fixa
  (`1234`) e cortado em `train`/`val`. Assim a distribuição de classes é a
  mesma em qualquer máquina.
- O conjunto de teste original do MNIST nunca é tocado pelo treinamento.
- Normalização: `float32` dividido por `255.0` → faixa `[0, 1]`, aplicada em
  `src/data.py::normalize`. Sem isso os gradientes ficam instáveis.
- Canal adicionado para casar com `Input(shape=(28, 28, 1))` das convoluções.

## Cluster sem Internet em nenhum nó

Se até `mgt1` estiver sem rota externa, copie o arquivo de uma máquina com
acesso e valide o checksum:

```bash
# em uma máquina com Internet
curl -LO https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
sha256sum mnist.npz

# no cluster
mkdir -p envs/tensorflow-hpc/data/raw
cp mnist.npz envs/tensorflow-hpc/data/raw/mnist.npz
cd envs/tensorflow-hpc && python scripts/prepare_data.py --data-dir data
```

O script detecta o arquivo em cache, valida o SHA-256 e apenas reorganiza os
splits — sem tocar a rede.

## Proteções implementadas

1. `prepare_data.py` **recusa-se a rodar dentro de uma alocação Slurm**
   (detecta `SLURM_JOB_ID`), com mensagem explicando o motivo. A exceção exige
   `--allow-compute-node-download`, para casos em que a política mude.
2. `src/data.py` falha com instrução explícita quando `mnist.npz` está ausente.
3. Os jobs Slurm verificam a presença do arquivo **antes** de treinar e
   encerram com código 4, sem tentar download.
4. Nenhum script de treino, avaliação ou inferência importa
   `tf.keras.datasets.mnist` (que baixaria dados silenciosamente).
