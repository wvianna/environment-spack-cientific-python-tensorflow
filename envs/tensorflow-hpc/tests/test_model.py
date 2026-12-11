"""Testes da arquitetura e do treinamento mínimo do modelo."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import model as model_module  # noqa: E402

tf = pytest.importorskip("tensorflow", reason="TensorFlow não instalado")


@pytest.fixture(scope="module")
def cnn():
    return model_module.build_cnn(tf, conv_filters=(8, 16), dense_units=32)


def test_formato_da_saida(cnn) -> None:
    assert cnn.input_shape == (None, 28, 28, 1)
    assert cnn.output_shape == (None, 10)


def test_parametros_positivos(cnn) -> None:
    assert model_module.count_parameters(cnn) > 0


def test_compilado_com_loss_correta(cnn) -> None:
    assert cnn.loss == "sparse_categorical_crossentropy"


def test_uma_epoca_em_cpu(cnn) -> None:
    """Treina alguns batches em CPU e verifica que a perda é finita.

    Este teste prova que o grafo executa; não mede desempenho.
    """
    rng = np.random.default_rng(0)
    x = rng.random((32, 28, 28, 1), dtype="float32")
    y = rng.integers(0, 10, size=(32,), dtype="int64")

    with tf.device("/CPU:0"):
        history = cnn.fit(x, y, epochs=1, batch_size=16, verbose=0)

    loss = float(history.history["loss"][0])
    assert np.isfinite(loss)
    assert 0.0 <= float(history.history["accuracy"][0]) <= 1.0


def test_probabilidades_somam_um(cnn) -> None:
    sample = np.zeros((1, 28, 28, 1), dtype="float32")
    probabilities = cnn.predict(sample, verbose=0)[0]
    assert probabilities.shape == (10,)
    assert abs(float(probabilities.sum()) - 1.0) < 1e-4


def test_resumo_em_texto(cnn) -> None:
    text = model_module.model_summary_text(tf, cnn)
    assert "mnist_cnn" in text or "Total params" in text
