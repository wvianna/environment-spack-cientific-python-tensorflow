"""Utilitários compartilhados do estudo de caso MNIST com TensorFlow.

Concentra três responsabilidades:
1. configurar o dispositivo (CPU/GPU) **antes** de importar TensorFlow;
2. controlar determinismo (sementes);
3. coletar metadados de execução — sem eles, um tempo medido não é evidência.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# --------------------------------------------------------------------------- #
# Configuração de dispositivo
# --------------------------------------------------------------------------- #
def configure_device_env(device: str) -> str:
    """Ajusta variáveis de ambiente para forçar CPU ou GPU.

    Precisa ser chamada **antes** de ``import tensorflow``: o TensorFlow
    inicializa o runtime CUDA no primeiro import e ignora mudanças posteriores.

    Parameters
    ----------
    device:
        ``"cpu"`` para esconder qualquer GPU, ``"gpu"`` ou ``"auto"`` para
        deixar o TensorFlow enxergar as GPUs disponíveis.

    Returns
    -------
    str
        O dispositivo normalizado (``"cpu"``, ``"gpu"`` ou ``"auto"``).
    """
    normalized = (device or "auto").strip().lower()
    if normalized not in {"cpu", "gpu", "auto"}:
        raise ValueError(f"device inválido: {device!r} (use cpu|gpu|auto)")

    if normalized == "cpu":
        # String vazia é o mecanismo oficial do runtime CUDA para esconder
        # todos os dispositivos; é mais confiável que "0" (que expõe a GPU 0).
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["NVIDIA_VISIBLE_DEVICES"] = "void"
    elif normalized == "gpu":
        # Respeita o que o Slurm expôs; não sobrescreve se já houver valor.
        os.environ.pop("NVIDIA_VISIBLE_DEVICES", None)
    return normalized


def resolve_tf_device(tf: Any, requested: str) -> str:
    """Traduz ``cpu|gpu|auto`` no nome concreto do dispositivo do TensorFlow.

    Levanta erro se GPU foi pedida e não existe — falhar cedo é melhor que
    treinar silenciosamente na CPU e registrar um "speedup" inválido.
    """
    requested = (requested or "auto").strip().lower()
    gpus = tf.config.list_physical_devices("GPU")

    if requested == "cpu":
        return "/CPU:0"
    if requested == "gpu":
        if not gpus:
            raise SystemExit(
                "ERRO: --device gpu solicitado, mas o TensorFlow não detectou "
                "GPU. Verifique CUDA_VISIBLE_DEVICES, o --gres do Slurm e o "
                "driver NVIDIA (scripts/check_gpu.py)."
            )
        return "/GPU:0"
    return "/GPU:0" if gpus else "/CPU:0"


def setup_tensorflow_runtime(tf: Any, gpus_expected: bool, threads: int | None = None) -> None:
    """Configura crescimento de memória, threads e logs do runtime.

    ``set_memory_growth`` evita que o TensorFlow reserve toda a VRAM da A2
    (16 GB), o que impediria duas execuções simultâneas no mesmo nó.

    ``threads`` fixa o paralelismo de CPU **programaticamente**, não apenas por
    variável de ambiente. Dentro de um job Slurm isso é obrigatório: o ambiente
    exportado por ``sbatch`` pode trazer ``OMP_NUM_THREADS`` de outra máquina e
    provocar oversubscription silenciosa.
    """
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            # Já inicializado nesta sessão; não é motivo para abortar.
            pass

    if threads and threads > 0:
        try:
            tf.config.threading.set_intra_op_parallelism_threads(threads)
            # Inter-op pequeno evita disputa entre operações independentes;
            # não domina o custo em CNNs sequenciais.
            tf.config.threading.set_inter_op_parallelism_threads(min(2, threads))
        except RuntimeError:
            # Runtime já inicializado: as variáveis de ambiente continuam valendo.
            pass

    if not gpus_expected:
        return
    tf.config.set_soft_device_placement(True)


def resolve_threads(explicit: int | None, config: dict[str, Any] | None = None) -> tuple[int, str]:
    """Decide o número de threads de CPU e informa de onde veio.

    Precedência:
        1. ``--threads`` (explícito, vence tudo);
        2. ``SLURM_CPUS_PER_TASK`` — a alocação é a fonte de verdade em job;
        3. ``threads`` do YAML de configuração;
        4. ``nproc``.

    O ponto crítico é o item 2 vir antes do ambiente herdado: um
    ``OMP_NUM_THREADS=64`` exportado no nó de login não pode sobreviver dentro de
    um job que recebeu 8 CPUs.
    """
    if explicit and explicit > 0:
        return explicit, "--threads"
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm and slurm.isdigit() and int(slurm) > 0:
        return int(slurm), "SLURM_CPUS_PER_TASK"
    if config and config.get("threads"):
        return int(config["threads"]), "config"
    if os.environ.get("OMP_NUM_THREADS", "").isdigit():
        return int(os.environ["OMP_NUM_THREADS"]), "OMP_NUM_THREADS"
    return os.cpu_count() or 1, "nproc"


# --------------------------------------------------------------------------- #
# Determinismo
# --------------------------------------------------------------------------- #
def set_seed(tf: Any, seed: int, deterministic_ops: bool = False) -> None:
    """Fixa sementes de Python, NumPy e TensorFlow.

    ``deterministic_ops=True`` força kernels determinísticos no GPU; é mais
    lento e só deve ser usado quando a reprodutibilidade bit-a-bit importa mais
    que o tempo de parede.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    tf.keras.utils.set_random_seed(seed)
    if deterministic_ops:
        tf.config.experimental.enable_op_determinism()


# --------------------------------------------------------------------------- #
# Configuração YAML
# --------------------------------------------------------------------------- #
def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Lê o YAML de configuração do experimento."""
    import yaml  # importado tarde: só quem usa config precisa de PyYAML

    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: YAML inválido (esperado mapeamento)")
    return data


# --------------------------------------------------------------------------- #
# Metadados
# --------------------------------------------------------------------------- #
def now_iso() -> str:
    """Instante atual em ISO-8601 com fuso (UTC)."""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _run(cmd: list[str]) -> str | None:
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def gpu_query() -> list[dict[str, str]]:
    """Consulta ``nvidia-smi`` e devolve uma lista de dicionários por GPU.

    Retorna lista vazia quando não há driver/GPU acessível (nó de CPU), sem
    tratar isso como erro — ausência de GPU é um fato do ambiente.
    """
    fields = ["index", "name", "uuid", "driver_version", "memory.total"]
    out = _run(
        [
            "nvidia-smi",
            f"--query-gpu={','.join(fields)}",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return []
    gpus = []
    for line in out.splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) != len(fields):
            continue
        gpus.append(dict(zip(fields, values, strict=True)))
    return gpus


def collect_metadata(device: str) -> dict[str, Any]:
    """Coleta tudo que é necessário para interpretar os tempos depois.

    Sem nó, partição, job id, dispositivo e versões, um tempo registrado não
    pode ser comparado com outro.
    """
    import tensorflow as tf  # import local: função só roda com TF carregado

    build_info = tf.sysconfig.get_build_info() if hasattr(tf.sysconfig, "get_build_info") else {}

    return {
        "timestamp": now_iso(),
        "hostname": socket.gethostname(),
        "node": os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
        "slurm": {
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "job_name": os.environ.get("SLURM_JOB_NAME"),
            "partition": os.environ.get("SLURM_JOB_PARTITION"),
            "nodelist": os.environ.get("SLURM_JOB_NODELIST"),
            "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
            "gres": os.environ.get("SLURM_JOB_GRES"),
        },
        "device_requested": device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "physical_devices": [
            f"{d.device_type}:{d.name}" for d in tf.config.list_physical_devices()
        ],
        "logical_gpus": [
            d.name for d in tf.config.list_logical_devices("GPU")
        ],
        "gpus_nvidia_smi": gpu_query(),
        "versions": {
            "python": sys.version.split()[0],
            "tensorflow": tf.__version__,
            "keras": tf.keras.__version__,
            "numpy": _safe_version("numpy"),
            "cuda_build": build_info.get("cuda_version", "n/a"),
            "cudnn_build": build_info.get("cudnn_version", "n/a"),
            "is_cuda_build": build_info.get("is_cuda_build", "n/a"),
            "compiler": build_info.get("cxx11_abi", "n/a"),
        },
        "system": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "tf_intra_op": os.environ.get("TF_NUM_INTRAOP_THREADS"),
            "tf_inter_op": os.environ.get("TF_NUM_INTEROP_THREADS"),
        },
    }


def _safe_version(module_name: str) -> str:
    try:
        module = __import__(module_name)
    except ImportError:
        return "n/a"
    return getattr(module, "__version__", "n/a")


# --------------------------------------------------------------------------- #
# E/S
# --------------------------------------------------------------------------- #
def json_dump(path: str | os.PathLike[str], payload: Any) -> None:
    """Grava JSON com indentação estável (diff legível no Git)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
        handle.write("\n")


def json_load(path: str | os.PathLike[str]) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def project_root() -> Path:
    """Raiz do projeto (``envs/tensorflow-hpc``), independente do CWD."""
    return Path(__file__).resolve().parent.parent


def resolve_path(value: str | os.PathLike[str]) -> Path:
    """Resolve caminho relativo contra a raiz do projeto, não contra o CWD.

    Jobs Slurm mudam de diretório com facilidade; caminhos relativos ao CWD
    produziriam resultados em lugares inesperados.
    """
    path = Path(value)
    return path if path.is_absolute() else project_root() / path
