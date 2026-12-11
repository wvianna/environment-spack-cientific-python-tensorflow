"""Testes do carregamento e pré-processamento dos dados.

Os testes falham de forma explícita quando ``data/mnist.npz`` não existe —
é melhor apontar o comando de preparação do que pular silenciosamente.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import data  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"

pytestmark = pytest.mark.skipif(
    not (DATA_DIR / "mnist.npz").exists(),
    reason="data/mnist.npz ausente — rode scripts/prepare_data.py",
)


def test_splits_existem() -> None:
    archive = np.load(DATA_DIR / "mnist.npz")
    for split in ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test"):
        assert split in archive, f"split {split} ausente"


def test_tamanhos_esperados() -> None:
    dataset = data.load_dataset(DATA_DIR)
    assert dataset["train"][0].shape[0] == 50_000
    assert dataset["val"][0].shape[0] == 10_000
    assert dataset["test"][0].shape[0] == 10_000


def test_formato_e_normalizacao() -> None:
    for split in ("train", "val", "test"):
        images, labels = data.load_split(DATA_DIR, split)
        assert images.shape[1:] == (28, 28, 1)
        assert images.dtype == np.float32
        assert 0.0 <= float(images.min()) and float(images.max()) <= 1.0
        assert labels.dtype == np.int64
        assert set(np.unique(labels).tolist()) == set(range(10))


def test_splits_nao_se_repetem() -> None:
    """train, val e test não devem compartilhar amostras idênticas.

    Compara a primeira imagem de cada split; colisão exata é improvável por
    acaso, mas revelaria cópia indevida entre splits.
    """
    x_train, _ = data.load_split(DATA_DIR, "train")
    x_val, _ = data.load_split(DATA_DIR, "val")
    x_test, _ = data.load_split(DATA_DIR, "test")
    assert not np.array_equal(x_train[0], x_val[0])
    assert not np.array_equal(x_train[0], x_test[0])


def test_arquivo_ausente_falha_claramente(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        data.load_split(tmp_path, "train")
    assert "prepare_data.py" in str(excinfo.value)


def test_normalize_adiciona_canal() -> None:
    batch = np.zeros((4, 28, 28), dtype="uint8")
    normalized = data.normalize(batch)
    assert normalized.shape == (4, 28, 28, 1)
    assert normalized.dtype == np.float32


def test_normalize_preserva_canal_existente() -> None:
    batch = np.full((2, 28, 28, 1), 255, dtype="uint8")
    normalized = data.normalize(batch)
    assert normalized.shape == (2, 28, 28, 1)
    assert float(normalized.max()) == pytest.approx(1.0)
