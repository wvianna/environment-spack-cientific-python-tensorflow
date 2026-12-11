#!/usr/bin/env python3
"""Treinamento da CNN no MNIST com medição de tempo por época.

Uso típico
----------
::

    python src/train.py --device cpu --config configs/mnist.yaml \\
        --out-dir results/cpu-manual

O dispositivo é decidido **antes** de importar o TensorFlow (ver
``utils.configure_device_env``); por isso o argparse roda antes do import.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Garante que `src/` esteja no sys.path quando o script é chamado de qualquer CWD.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import utils  # noqa: E402  (import depois do ajuste de sys.path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Treina uma CNN pequena no MNIST e registra tempos por época."
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["cpu", "gpu", "auto"],
        help="Dispositivo do TensorFlow. 'cpu' esconde qualquer GPU.",
    )
    parser.add_argument(
        "--config", default="configs/mnist.yaml", help="YAML de hiperparâmetros."
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Diretório de saída (default: results/<device>-<timestamp>).",
    )
    parser.add_argument(
        "--run-name", default=None, help="Nome curto do experimento (rótulo)."
    )
    # Sobrescritas pontuais: úteis para smoke tests sem editar o YAML.
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--limit-train",
        type=int,
        default=None,
        help="Usa apenas N amostras de treino (smoke test).",
    )
    parser.add_argument(
        "--limit-val", type=int, default=None, help="Usa apenas N amostras de validação."
    )
    parser.add_argument(
        "--warmup-batches",
        type=int,
        default=None,
        help="Passos de aquecimento antes de medir (default: do YAML).",
    )
    parser.add_argument(
        "--deterministic-ops",
        action="store_true",
        help="Ativa kernels determinísticos (mais lento; reprodutibilidade bit-a-bit).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # 1) Dispositivo ANTES do import do TensorFlow.
    device = utils.configure_device_env(args.device)

    import numpy as np  # noqa: PLC0415
    import tensorflow as tf  # noqa: PLC0415

    import data as data_module  # noqa: PLC0415
    import model as model_module  # noqa: PLC0415

    # 2) Configuração: YAML + sobrescritas de CLI.
    config = utils.load_config(utils.resolve_path(args.config))
    epochs = args.epochs if args.epochs is not None else int(config["epochs"])
    batch_size = (
        args.batch_size if args.batch_size is not None else int(config["batch_size"])
    )
    learning_rate = (
        args.learning_rate
        if args.learning_rate is not None
        else float(config["learning_rate"])
    )
    seed = args.seed if args.seed is not None else int(config["seed"])
    warmup_batches = (
        args.warmup_batches
        if args.warmup_batches is not None
        else int(config.get("warmup_batches", 0))
    )
    data_dir = utils.resolve_path(config.get("data_dir", "data"))
    model_cfg = config.get("model", {})

    # 3) Runtime e determinismo.
    utils.set_seed(tf, seed, deterministic_ops=args.deterministic_ops)
    tf_device = utils.resolve_tf_device(tf, device)
    utils.setup_tensorflow_runtime(tf, gpus_expected=tf_device.startswith("/GPU"))

    print(f"[train] tensorflow={tf.__version__} device={tf_device}", flush=True)
    print(
        "[train] physical devices="
        f"{[d.device_type for d in tf.config.list_physical_devices()]}",
        flush=True,
    )

    # 4) Dados.
    x_train, y_train = data_module.load_split(data_dir, "train")
    x_val, y_val = data_module.load_split(data_dir, "val")
    if args.limit_train:
        x_train, y_train = x_train[: args.limit_train], y_train[: args.limit_train]
    if args.limit_val:
        x_val, y_val = x_val[: args.limit_val], y_val[: args.limit_val]
    print(
        f"[train] treino={x_train.shape[0]} validação={x_val.shape[0]}", flush=True
    )

    # 5) Modelo.
    model = model_module.build_cnn(
        tf,
        conv_filters=tuple(model_cfg.get("conv_filters", (32, 64))),
        dense_units=int(model_cfg.get("dense_units", 128)),
        dropout=float(model_cfg.get("dropout", 0.3)),
        learning_rate=learning_rate,
        input_shape=data_module.IMAGE_SHAPE,
    )

    out_dir = (
        utils.resolve_path(args.out_dir)
        if args.out_dir
        else utils.project_root()
        / "results"
        / f"{device}-{time.strftime('%Y%m%d-%H%M%S')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or out_dir.name

    # 6) Aquecimento: primeira chamada compila o grafo e inicializa o runtime
    # CUDA. Sem isso, a época 1 absorveria esse custo e o speedup seria falso.
    with tf.device(tf_device):
        if warmup_batches > 0:
            start = time.perf_counter()
            for index in range(warmup_batches):
                begin = index * batch_size
                xb = x_train[begin : begin + batch_size]
                yb = y_train[begin : begin + batch_size]
                if xb.shape[0] == 0:
                    break
                model.train_on_batch(xb, yb)
            warmup_seconds = time.perf_counter() - start
        else:
            warmup_seconds = 0.0
    print(
        f"[train] warm-up: {warmup_batches} batches em {warmup_seconds:.3f}s",
        flush=True,
    )

    # 7) Treinamento medido época a época.
    history: list[dict[str, float]] = []
    epoch_seconds: list[float] = []
    total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        with tf.device(tf_device):
            result = model.fit(
                x_train,
                y_train,
                validation_data=(x_val, y_val),
                epochs=1,
                batch_size=batch_size,
                verbose=2,
            )
        epoch_time = time.perf_counter() - epoch_start
        epoch_seconds.append(epoch_time)

        record = {
            "epoch": epoch,
            "loss": float(result.history["loss"][0]),
            "accuracy": float(result.history["accuracy"][0]),
            "val_loss": float(result.history["val_loss"][0]),
            "val_accuracy": float(result.history["val_accuracy"][0]),
            "epoch_seconds": round(epoch_time, 4),
        }
        history.append(record)
        print(
            f"[train] época {epoch}/{epochs} "
            f"loss={record['loss']:.4f} acc={record['accuracy']:.4f} "
            f"val_loss={record['val_loss']:.4f} val_acc={record['val_accuracy']:.4f} "
            f"tempo={epoch_time:.3f}s",
            flush=True,
        )

    total_train_seconds = time.perf_counter() - total_start

    # 8) Métricas de hardware pós-treino.
    gpu_peak_mb = None
    if tf_device.startswith("/GPU"):
        try:
            info = tf.config.experimental.get_memory_info("GPU:0")
            gpu_peak_mb = round(info.get("peak", 0) / (1024**2), 2)
        except Exception:  # noqa: BLE001 - métrica opcional, não deve falhar o job
            gpu_peak_mb = None

    # 9) Persistência.
    model_path = out_dir / "model.keras"
    model.save(model_path)

    metadata = utils.collect_metadata(device)
    metadata.update(
        {
            "run_name": run_name,
            "device_used": tf_device,
            "model": {
                "name": model.name,
                "conv_filters": list(model_cfg.get("conv_filters", (32, 64))),
                "dense_units": int(model_cfg.get("dense_units", 128)),
                "dropout": float(model_cfg.get("dropout", 0.3)),
                "parameters": model_module.count_parameters(model),
            },
            "hyperparameters": {
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "seed": seed,
                "warmup_batches": warmup_batches,
                "deterministic_ops": bool(args.deterministic_ops),
                "train_samples": int(x_train.shape[0]),
                "validation_samples": int(x_val.shape[0]),
                "limit_train": args.limit_train,
                "limit_val": args.limit_val,
            },
            "timing": {
                "warmup_seconds": round(warmup_seconds, 4),
                "total_train_seconds": round(total_train_seconds, 4),
                "mean_epoch_seconds": round(
                    float(np.mean(epoch_seconds)), 4
                ),
                "min_epoch_seconds": round(float(np.min(epoch_seconds)), 4),
                "max_epoch_seconds": round(float(np.max(epoch_seconds)), 4),
            },
            "gpu_peak_memory_mb": gpu_peak_mb,
            "final_metrics": {
                "loss": history[-1]["loss"],
                "accuracy": history[-1]["accuracy"],
                "val_loss": history[-1]["val_loss"],
                "val_accuracy": history[-1]["val_accuracy"],
            },
        }
    )

    utils.json_dump(out_dir / "history.json", history)
    utils.json_dump(out_dir / "metadata.json", metadata)
    utils.json_dump(out_dir / "config.json", config)
    (out_dir / "model_summary.txt").write_text(
        model_module.model_summary_text(tf, model), encoding="utf-8"
    )

    print(f"[train] modelo salvo em {model_path}", flush=True)
    print(f"[train] metadados em {out_dir / 'metadata.json'}", flush=True)
    print(
        f"[train] tempo total de treino: {total_train_seconds:.3f}s "
        f"({float(np.mean(epoch_seconds)):.3f}s/época)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
