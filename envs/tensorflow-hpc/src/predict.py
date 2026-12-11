#!/usr/bin/env python3
"""Inferência com o modelo treinado.

Dois modos:
    --index N   usa a N-ésima imagem do split de teste
    --image P   usa um arquivo PNG/JPG (convertido para escala de cinza 28x28)

Saída: uma figura com a imagem, as 3 classes mais prováveis e a barra de
probabilidades, além do JSON com o resultado.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import utils  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inferência em uma imagem MNIST.")
    parser.add_argument("--out-dir", required=True, help="Diretório com model.keras.")
    parser.add_argument("--model", default=None)
    parser.add_argument("--index", type=int, default=None, help="Índice no split de teste.")
    parser.add_argument("--image", default=None, help="Caminho de uma imagem 28x28.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--config", default="configs/mnist.yaml")
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args(argv)


def _load_image(path: Path, size: int = 28) -> np.ndarray:
    """Lê uma imagem externa e a adapta ao formato esperado pelo modelo."""
    from PIL import Image  # noqa: PLC0415

    image = Image.open(path).convert("L").resize((size, size), Image.LANCZOS)
    array = np.asarray(image, dtype="float32")
    # MNIST tem dígitos claros em fundo escuro; imagens comuns vêm invertidas.
    if array.mean() > 127:
        array = 255.0 - array
    return (array / 255.0)[np.newaxis, ..., np.newaxis]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.index is None and args.image is None:
        raise SystemExit("ERRO: informe --index ou --image")

    utils.configure_device_env("cpu")

    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    import tensorflow as tf  # noqa: PLC0415

    import data as data_module  # noqa: PLC0415

    out_dir = utils.resolve_path(args.out_dir)
    model_path = (
        utils.resolve_path(args.model) if args.model else out_dir / "model.keras"
    )
    model = tf.keras.models.load_model(model_path)

    true_label: int | None = None
    if args.image:
        source = utils.resolve_path(args.image)
        batch = _load_image(source)
        description = f"arquivo {source}"
    else:
        config = utils.load_config(utils.resolve_path(args.config))
        data_dir = (
            utils.resolve_path(args.data_dir)
            if args.data_dir
            else utils.resolve_path(config.get("data_dir", "data"))
        )
        x_test, y_test = data_module.load_split(data_dir, "test")
        if not 0 <= args.index < x_test.shape[0]:
            raise SystemExit(
                f"ERRO: índice {args.index} fora do intervalo "
                f"[0, {x_test.shape[0] - 1}]"
            )
        batch = x_test[args.index : args.index + 1]
        true_label = int(y_test[args.index])
        description = f"teste[{args.index}]"

    probabilities = model.predict(batch, verbose=0)[0]
    order = np.argsort(probabilities)[::-1][: args.top_k]
    predicted = int(order[0])

    print(f"[predict] entrada: {description}")
    if true_label is not None:
        print(f"[predict] rótulo real: {true_label}")
    print(f"[predict] predição: {predicted} ({probabilities[predicted]:.4f})")
    for label in order:
        print(f"[predict]   classe {int(label)}: {probabilities[label]:.4f}")

    fig, (ax_image, ax_bar) = plt.subplots(
        1, 2, figsize=(7, 3), gridspec_kw={"width_ratios": [1, 2]}
    )
    ax_image.imshow(batch[0].squeeze(), cmap="gray")
    ax_image.set_title(
        "real=" + (str(true_label) if true_label is not None else "?")
        + f" pred={predicted}",
        fontsize=10,
    )
    ax_image.axis("off")

    ax_bar.barh(
        [str(int(i)) for i in order][::-1],
        [float(probabilities[i]) for i in order][::-1],
        color="tab:blue",
    )
    ax_bar.set_xlim(0, 1)
    ax_bar.set_xlabel("probabilidade")
    ax_bar.set_title(f"top-{args.top_k}")
    fig.tight_layout()

    figure_path = out_dir / "prediction.png"
    fig.savefig(figure_path, dpi=130)
    plt.close(fig)

    utils.json_dump(
        out_dir / "prediction.json",
        {
            "input": description,
            "true_label": true_label,
            "predicted": predicted,
            "probabilities": [float(p) for p in probabilities],
            "top_k": [int(i) for i in order],
            "figure": str(figure_path),
            "timestamp": utils.now_iso(),
        },
    )
    print(f"[predict] figura: {figure_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
