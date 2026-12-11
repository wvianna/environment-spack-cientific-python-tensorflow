#!/usr/bin/env python3
"""Avaliação independente do modelo treinado.

Usa **somente** o split de teste, que não participa do treinamento nem da
validação. Treinar e olhar a acurácia de treino não prova nada: um modelo pode
decorar o conjunto e falhar em dados novos.

Produz:
    metrics.json            — acurácia, métricas por classe, matriz de confusão
    confusion_matrix.png    — matriz visual
    classification_report.txt
    misclassified.png       — amostras de erros (evidência qualitativa)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import utils  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Avalia o modelo no split de teste.")
    parser.add_argument(
        "--model",
        default=None,
        help="Caminho do model.keras (default: <out-dir>/model.keras).",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Diretório com model.keras; recebe os artefatos de avaliação.",
    )
    parser.add_argument(
        "--data-dir", default=None, help="Diretório dos dados (default: do YAML)."
    )
    parser.add_argument("--config", default="configs/mnist.yaml")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--limit-test", type=int, default=None, help="Avalia apenas N amostras."
    )
    parser.add_argument(
        "--max-examples", type=int, default=12, help="Erros exibidos na figura."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    utils.configure_device_env("cpu")  # avaliar em CPU evita disputa por GPU

    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    import tensorflow as tf  # noqa: PLC0415
    from sklearn.metrics import (  # noqa: PLC0415
        accuracy_score,
        classification_report,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    import data as data_module  # noqa: PLC0415

    out_dir = utils.resolve_path(args.out_dir)
    model_path = (
        utils.resolve_path(args.model) if args.model else out_dir / "model.keras"
    )
    if not model_path.exists():
        raise SystemExit(f"ERRO: modelo não encontrado: {model_path}")

    config = utils.load_config(utils.resolve_path(args.config))
    data_dir = (
        utils.resolve_path(args.data_dir)
        if args.data_dir
        else utils.resolve_path(config.get("data_dir", "data"))
    )

    print(f"[evaluate] modelo={model_path}", flush=True)
    model = tf.keras.models.load_model(model_path)

    x_test, y_test = data_module.load_split(data_dir, "test")
    if args.limit_test:
        x_test, y_test = x_test[: args.limit_test], y_test[: args.limit_test]
    print(f"[evaluate] amostras de teste={x_test.shape[0]}", flush=True)

    probabilities = model.predict(x_test, batch_size=args.batch_size, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    confidence = probabilities.max(axis=1)

    labels = list(range(probabilities.shape[1]))
    accuracy = float(accuracy_score(y_test, predictions))
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, predictions, labels=labels, zero_division=0
    )

    print(f"[evaluate] acurácia de teste = {accuracy:.4f}", flush=True)

    per_class = [
        {
            "class": int(label),
            "precision": round(float(precision[label]), 6),
            "recall": round(float(recall[label]), 6),
            "f1": round(float(f1[label]), 6),
            "support": int(support[label]),
        }
        for label in labels
    ]

    report_text = classification_report(
        y_test, predictions, labels=labels, digits=4, zero_division=0
    )
    (out_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")

    # Matriz de confusão: mostra *onde* o modelo erra, não só quanto erra.
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if matrix[row, col] > matrix.max() / 2 else "black",
            )
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_xticks(labels)
    ax.set_yticks(labels)
    ax.set_title(f"Matriz de confusão — MNIST (acurácia {accuracy:.4f})")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    # Amostras incorretas: evidência de que a acurácia média esconde padrões.
    wrong = np.flatnonzero(predictions != y_test)[: args.max_examples]
    if wrong.size:
        cols = 4
        rows = int(np.ceil(wrong.size / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.4))
        axes = np.atleast_1d(axes).ravel()
        for axis in axes:
            axis.axis("off")
        for axis, index in zip(axes, wrong, strict=False):
            axis.imshow(x_test[index].squeeze(), cmap="gray")
            axis.set_title(
                f"real={y_test[index]} pred={predictions[index]}\n"
                f"conf={confidence[index]:.3f}",
                fontsize=8,
            )
            axis.axis("off")
        fig.suptitle("Exemplos classificados incorretamente")
        fig.tight_layout()
        fig.savefig(out_dir / "misclassified.png", dpi=130)
        plt.close(fig)

    metrics = {
        "evaluated_at": utils.now_iso(),
        "model_path": str(model_path),
        "samples": int(x_test.shape[0]),
        "accuracy": round(accuracy, 6),
        "mean_confidence": round(float(confidence.mean()), 6),
        "errors": int((predictions != y_test).sum()),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
        "macro_f1": round(
            float(f1.mean()), 6
        ),
        "device": "cpu",
    }
    metrics.update(
        {
            "metadata": utils.collect_metadata("cpu"),
        }
    )
    utils.json_dump(out_dir / "metrics.json", metrics)

    print(f"[evaluate] macro-F1 = {float(f1.mean()):.4f}", flush=True)
    print(f"[evaluate] artefatos em {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
