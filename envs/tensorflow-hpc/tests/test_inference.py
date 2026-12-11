"""Testes de persistência do modelo e de inferência ponta a ponta.

Cobrem o ciclo que o usuário realmente executa:
treina (2 batches) -> salva -> recarrega -> prediz -> compara com o original.
"""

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
def trained_model(tmp_path_factory):
    """Modelo minúsculo, treinado o suficiente para gerar predições estáveis."""
    rng = np.random.default_rng(42)
    x = rng.random((64, 28, 28, 1), dtype="float32")
    y = rng.integers(0, 10, size=(64,), dtype="int64")

    cnn = model_module.build_cnn(tf, conv_filters=(8, 16), dense_units=32)
    with tf.device("/CPU:0"):
        cnn.fit(x, y, epochs=1, batch_size=16, verbose=0)

    path = tmp_path_factory.mktemp("model") / "model.keras"
    cnn.save(path)
    return path, cnn, x


def test_modelo_salvo_existe(trained_model) -> None:
    path, _, _ = trained_model
    assert path.exists()
    assert path.stat().st_size > 0


def test_modelo_pode_ser_recarregado(trained_model) -> None:
    path, _, x = trained_model
    reloaded = tf.keras.models.load_model(path)
    assert reloaded.output_shape == (None, 10)

    original = trained_model[1].predict(x[:4], verbose=0)
    restored = reloaded.predict(x[:4], verbose=0)
    assert np.allclose(original, restored, atol=1e-6)


def test_inferencia_retorna_classe_valida(trained_model) -> None:
    path, _, x = trained_model
    reloaded = tf.keras.models.load_model(path)
    probabilities = reloaded.predict(x[:1], verbose=0)[0]
    predicted = int(np.argmax(probabilities))
    assert 0 <= predicted <= 9
    assert abs(float(probabilities.sum()) - 1.0) < 1e-4


def test_inferencia_em_lote(trained_model) -> None:
    path, _, x = trained_model
    reloaded = tf.keras.models.load_model(path)
    probabilities = reloaded.predict(x, batch_size=16, verbose=0)
    assert probabilities.shape == (x.shape[0], 10)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4)
