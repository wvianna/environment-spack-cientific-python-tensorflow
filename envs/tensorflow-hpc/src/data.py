"""Carregamento e preparação do conjunto MNIST.

Os dados são lidos de ``data/mnist.npz`` — um arquivo local gerado por
``scripts/prepare_data.py``. Nenhum script de treinamento acessa a Internet:
neste cluster **somente o nó de gerenciamento (mgt1) tem rota externa**, e os
nós de CPU/GPU não têm. O arquivo fica em ``/home`` (NFS), portanto é visível
de todos os nós depois de preparado uma única vez no login.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

DATA_FILE = "mnist.npz"
IMAGE_SHAPE = (28, 28, 1)
NUM_CLASSES = 10


def _data_path(data_dir: str | os.PathLike[str]) -> Path:
    path = Path(data_dir) / DATA_FILE
    if not path.exists():
        raise SystemExit(
            f"ERRO: {path} não encontrado.\n"
            "Os nós de cálculo NÃO têm acesso à Internet: o dataset precisa ser\n"
            "preparado uma única vez no nó de gerenciamento (mgt1), antes do Slurm:\n"
            "    cd envs/tensorflow-hpc\n"
            f"    python scripts/prepare_data.py --data-dir {data_dir}\n"
            "Depois disso, /home (NFS) torna data/mnist.npz visível a todos os nós."
        )
    return path


def normalize(images: np.ndarray) -> np.ndarray:
    """Converte uint8 [0, 255] em float32 [0, 1] e adiciona o canal.

    A normalização é obrigatória: manter valores 0–255 deixa os gradientes
    instáveis e a convergência errática, o que contaminaria a comparação
    CPU × GPU (o modelo nem aprenderia).
    """
    array = images.astype("float32") / 255.0
    if array.ndim == 3:  # (N, 28, 28) -> (N, 28, 28, 1)
        array = array[..., np.newaxis]
    return array


def load_split(
    data_dir: str | os.PathLike[str], split: str
) -> tuple[np.ndarray, np.ndarray]:
    """Carrega um split (``train``, ``val`` ou ``test``) já normalizado."""
    if split not in {"train", "val", "test"}:
        raise ValueError(f"split inválido: {split!r}")
    with np.load(_data_path(data_dir)) as archive:
        images = archive[f"x_{split}"]
        labels = archive[f"y_{split}"]
    return normalize(images), labels.astype("int64")


def load_dataset(data_dir: str | os.PathLike[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Carrega os três splits de uma vez."""
    return {split: load_split(data_dir, split) for split in ("train", "val", "test")}


def describe(data_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Resumo do dataset para relatório e testes de sanidade."""
    summary: dict[str, Any] = {"file": str(_data_path(data_dir))}
    for split in ("train", "val", "test"):
        images, labels = load_split(data_dir, split)
        summary[split] = {
            "images": int(images.shape[0]),
            "shape": list(images.shape[1:]),
            "dtype": str(images.dtype),
            "pixel_min": float(images.min()),
            "pixel_max": float(images.max()),
            "labels": sorted(int(v) for v in np.unique(labels)),
        }
    return summary
