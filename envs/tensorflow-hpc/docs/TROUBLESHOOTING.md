# Troubleshooting

Todos os itens abaixo foram observados **neste cluster**, nesta instalação.
Soluções não testadas estão marcadas como tal.

---

## 1. `no environment in envs/tensorflow-hpc`

**Sintoma**

```text
$ spack -e envs/tensorflow-hpc concretize
==> Error: no environment in envs/tensorflow-hpc
```

**Causa** — o CWD não era a raiz do workspace (o terminal estava em
`/opt/software/spack/var/spack/repos/builtin/packages/py-tensorflow` depois de
um `cd` anterior). O Spack resolve `-e` relativo ao CWD.

**Solução** — usar caminho absoluto, que é imune a `cd` acidental:

```bash
ENV=/home/william.vianna/spack/env-skill/envs/tensorflow-hpc
spack -e "$ENV" concretize
```

---

## 2. `ValueError: NoneType copy mode not allowed` ao salvar o modelo

**Sintoma**

```text
ValueError: NoneType copy mode not allowed
  File ".../keras/src/backend/common/variables.py", line 460, in __array__
```

O treino roda, as métricas saem, e o `model.save()` falha no fim.

**Causa** — Keras 3.16 (instalado por padrão pelo TensorFlow 2.18) chama
`np.array(..., copy=None)` ao serializar, o que exige NumPy ≥ 2. A view do Spack
fornece NumPy 1.26.4, e trocar o NumPy quebraria SciPy/sklearn compilados contra
ele.

**Solução aplicada** — fixar `keras==3.6.0`:

```bash
venv/bin/python -m pip install "keras==3.6.0"
venv/bin/python -m pip freeze | grep -v '@ file:///' | sort -f > requirements.lock.txt
```

Verificar com o smoke test (`bash scripts/smoke_test.sh`), que exercita
`model.save()`.

---

## 3. `ModuleNotFoundError: No module named 'utils'`

**Sintoma** ao rodar `python scripts/compare_results.py`.

**Causa** — o script adicionava `scripts/` ao `sys.path`, mas `utils.py` está
em `src/`.

**Solução** — corrigido para inserir `src/`:

```python
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
```

---

## 4. SHA-256 do MNIST não confere

**Sintoma**

```text
ERRO: SHA-256 do mnist.npz não confere.
  esperado: 731c5ac6...40ed0
  obtido:   731c5ac6...b673d1
```

**Causa** — o hash esperado no script estava errado (transcrito de memória). O
arquivo baixado de `storage.googleapis.com` estava correto.

**Solução** — o valor correto, confirmado por duas execuções independentes do
download, é:

```text
731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1
```

O script já foi corrigido. Se um mirror diferente for usado, o hash **deve**
divergir — nesse caso use `--skip-checksum` apenas com procedência conhecida, e
registre a origem.

---

## 5. `failed call to cuInit: CUDA_ERROR_NO_DEVICE`

**Sintoma** no nó de login ou em job de CPU:

```text
E ... failed call to cuInit: INTERNAL: CUDA error: Failed call to cuInit:
CUDA_ERROR_NO_DEVICE: no CUDA-capable device is detected
```

**Causa** — comportamento esperado. `mgt1` não tem GPU; em jobs de CPU,
`CUDA_VISIBLE_DEVICES=""` esconde as GPUs de propósito.

**O que fazer** — nada. O TensorFlow cai para CPU e o script segue.

**Quando é problema** — se aparecer em `slurm/mnist_gpu.slurm` (cenário C), então:

```bash
scontrol show job "$SLURM_JOB_ID" | grep -i gres
echo "$CUDA_VISIBLE_DEVICES"
nvidia-smi -L
```

`CUDA_VISIBLE_DEVICES` deve estar definido pelo Slurm e `nvidia-smi -L` deve
listar `NVIDIA A2`.

---

## 6. Avisos `Unable to register cuFFT/cuDNN/cuBLAS factory`

**Sintoma**

```text
E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:477] Unable to register
cuFFT factory: Attempting to register factory for plugin cuFFT when one has
already been registered
```

**Causa** — registro duplicado de plugins, típico quando os wheels
`nvidia-*-cu12` estão no `LD_LIBRARY_PATH` **e** o TensorFlow já carrega os seus.

**Solução** — benigno; ignorar. Não afeta resultado nem desempenho. Para reduzir
ruído: `export TF_CPP_MIN_LOG_LEVEL=3`.

---

## 7. `This TensorFlow binary is optimized to use available CPU instructions`

**Sintoma**

```text
I tensorflow/core/platform/cpu_feature_guard.cc:210] This TensorFlow binary is
optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: AVX2 FMA, ...
```

**Causa** — aviso informativo: o wheel já usa AVX2/FMA no caminho crítico, mas
há instruções opcionais não compiladas.

**Solução** — ignorar. O EPYC 7302 tem AVX2; o wheel aproveita.

---

## 8. Job falha com `exit 4` — `data/mnist.npz` ausente

**Causa** — os nós de cálculo **não têm Internet**. O job se recusa a baixar.

**Solução** — preparar no nó de login, antes de submeter:

```bash
cd ~/spack/env-skill/envs/tensorflow-hpc
source scripts/env-common.sh
python scripts/prepare_data.py --data-dir data
ls -lh data/mnist.npz          # 11 MB
```

`/home` é NFS, então o arquivo fica imediatamente visível nos nós.

---

## 9. `prepare_data.py` recusa rodar dentro de alocação Slurm

**Sintoma**

```text
ERRO: tentativa de baixar dados dentro de uma alocação Slurm.
```

**Causa** — proteção intencional. Só `mgt1` tem rota externa.

**Solução** — rodar fora do Slurm. Se a política do cluster mudar:

```bash
python scripts/prepare_data.py --data-dir data --allow-compute-node-download
```

---

## 10. `bootstrap-venv.sh` recusa rodar em job

**Sintoma**

```text
erro: bootstrap-venv.sh instala pacotes e exige Internet.
       Rode no nó de login (mgt1), fora de qualquer alocação Slurm.
```

**Causa** — proteção intencional (`pip install` precisa de rede).

**Solução** — criar a venv em `mgt1`. Em jobs, apenas `source scripts/env-common.sh`.

---

## 11. `spack`: comando não encontrado em job Slurm

**Sintoma** — `env-common.sh` não ativa o ambiente; variáveis do Spack ausentes.

**Causa** — `spack` é um script que precisa de `setup-env.sh` em shell não
interativo.

**Solução** — `env-common.sh` já trata isso silenciosamente, e a venv funciona
sem o Spack carregado (a view está linkada por `.pth` e a venv tem `RPATH` para
as libs do Python do Spack). Se precisar do Spack explicitamente:

```bash
source "$(spack location -r)/share/spack/setup-env.sh"
```

---

## 12. `libcudart.so.12: cannot open shared object file`

**Causa** — `LD_LIBRARY_PATH` sem os diretórios `nvidia/*/lib` da venv.

**Solução**

```bash
source scripts/env-common.sh     # exporta LD_LIBRARY_PATH automaticamente
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

Se persistir:

```bash
find venv/lib/python3.11/site-packages/nvidia -maxdepth 2 -type d -name lib
```

---

## 13. Job fica `PENDING (Resources)` por muito tempo na partição `gpu`

**Causa** — há apenas **1 nó GPU** (`pedro-alvares-cabral`) com 2 GPUs. Se ambos
estiverem alocados, o job espera.

**Diagnóstico**

```bash
squeue -u $USER -o "%.8i %.22j %.10T %R"
scontrol show node pedro-alvares-cabral | grep -E "AllocTRES|State"
squeue -p gpu
```

**Alternativas** — esperar; reduzir `--cpus-per-task`; ou rodar B/C depois de
liberar as GPUs. **Não** cancele jobs de terceiros.

---

## 14. Tempo muito diferente entre execuções do mesmo cenário

**Causa** — nós compartilhados. O grau de contenção entra no tempo medido.

**Mitigação** — registrar `slurm-context.txt` de cada execução, comparar apenas
execuções com o mesmo número de CPUs, e não reportar diferenças abaixo da
variabilidade observada.

---

## 15. GPU detectada mas sem ganho de tempo

**Não é bug.** Para um modelo deste tamanho no MNIST, com `batch_size=128`:

- cada passa forward/backward é rápida;
- a transferência CPU→GPU e a sincronização custam;
- a CPU do EPYC 7302 com AVX2 é eficiente em kernels pequenos.

Verifique primeiro se a GPU foi **realmente** usada:

```bash
cat results/c-job*/check_gpu.json | head -n 20
```

Se `"result": "PASS"` e o ganho for pequeno ou negativo, o resultado é legítimo:
é a resposta empírica para este modelo, não uma falha de configuração.

---

## 16. Como coletar evidência de uma falha

```bash
sacct -j <jobid> --format=JobID,JobName,State,Elapsed,ExitCode,MaxRSS,ReqCPUS,ReqTRES
cat logs/slurm-<jobname>-<jobid>.err
cat results/<run>/slurm-context.txt 2>/dev/null
scontrol show job <jobid>
```

Sempre anexar `metadata.json` quando o problema for de medição.
