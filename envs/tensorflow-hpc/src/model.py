"""Definição da rede neural convolucional usada no estudo de caso MNIST.

Arquitetura propositalmente pequena: o objetivo é didático e a comparação
CPU × GPU precisa de um modelo cujo custo computacional seja perceptível sem
tornar cada experimento longo.
"""

from __future__ import annotations

from typing import Any

INPUT_SHAPE = (28, 28, 1)
NUM_CLASSES = 10


def build_cnn(
    tf: Any,
    conv_filters: tuple[int, int] = (32, 64),
    dense_units: int = 128,
    dropout: float = 0.3,
    learning_rate: float = 1e-3,
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
):
    """Constrói e compila a CNN.

    Estrutura:
        Conv2D(f1, 3x3) -> ReLU -> MaxPool(2x2)
        Conv2D(f2, 3x3) -> ReLU -> MaxPool(2x2)
        Flatten -> Dense(dense_units) -> ReLU -> Dropout
        Dense(num_classes) -> Softmax

    As duas convoluções são o motivo de a GPU ajudar: são milhares de
    multiplicações de matrizes pequenas que se beneficiam de paralelismo.
    """
    keras = tf.keras

    model = keras.Sequential(
        [
            keras.layers.Input(shape=input_shape, name="entrada"),
            keras.layers.Conv2D(
                conv_filters[0], kernel_size=3, activation="relu", name="conv1"
            ),
            keras.layers.MaxPooling2D(pool_size=2, name="pool1"),
            keras.layers.Conv2D(
                conv_filters[1], kernel_size=3, activation="relu", name="conv2"
            ),
            keras.layers.MaxPooling2D(pool_size=2, name="pool2"),
            keras.layers.Flatten(name="flatten"),
            keras.layers.Dense(dense_units, activation="relu", name="densa"),
            keras.layers.Dropout(dropout, name="dropout"),
            keras.layers.Dense(num_classes, activation="softmax", name="saida"),
        ],
        name="mnist_cnn",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def model_summary_text(tf: Any, model: Any) -> str:
    """Devolve o ``summary()`` como texto (para salvar em arquivo)."""
    lines: list[str] = []
    model.summary(print_fn=lambda line, **_: lines.append(line))
    return "\n".join(lines)


def count_parameters(model: Any) -> int:
    """Número total de parâmetros treináveis."""
    return int(sum(int(w.numpy().size) for w in model.trainable_weights))
