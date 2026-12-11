#!/usr/bin/env python3
"""Treinamento da CNN no MNIST com medição de tempo por época e repetições.

Metodologia (ver ``docs/EXPERIMENTS.md``)
-----------------------------------------
1. **Threads explícitos.** Intra-op/inter-op parallelism é fixado a partir da
   alocação do Slurm (``SLURM_CPUS_PER_TASK``), não do shell que submeteu. O
   ambiente exportado por ``sbatch`` não pode vazar ``OMP_NUM_THREADS`` de uma
   máquina com outro número de CPUs.
2. **Warm-up pelo caminho real.** O aquecimento usa ``model.fit`` (não
   ``train_on_batch``), porque é ``fit`` que traça a ``tf.function`` usada no
   laço medido. Sem isso, a época 1 absorve compilação/retraçado — custo que no
   GPU é grande e tornaria a GPU artificialmente lenta.
3. **Repetições.** Cada repetição reconstrói o modelo com a mesma semente e
   mede as épocas do zero. O tempo reportado é a **mediana** entre repetições:
   um pico de contenção do nó não desloca a conclusão.
4. **Regime estacionário.** Além do total (que inclui a época 1), registra-se a
   soma das épocas 2..N — o número que se aproxima do custo amortizado.

O dispositivo é decidido **antes** de importar o TensorFlow (ver
``utils.configure_device_env``); por isso o argparse roda antes do import.
"""

from __future__ import annotations

import argparse
import statistics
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
        "--repeats",
        type=int,
        default=None,
        help="Repetições completas do treino; o tempo reportado é a mediana.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help=(
            "Threads intra-op/inter-op. Default: SLURM_CPUS_PER_TASK dentro de "
            "job, senão o valor da configuração/nproc."
        ),
    )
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
        help="Batches de aquecimento via fit (default: do YAML).",
    )
    parser.add_argument(
        "--deterministic-ops",
        action="store_true",
        help="Ativa kernels determinísticos (mais lento; reprodutibilidade bit-a-bit).",
    )
    return parser.parse_args(argv)


def _resolve_repeats(args_repeats: int | None, config: dict) -> int:
    if args_repeats is not None:
        return max(1, args_repeats)
    return max(1, int(config.get("repeats", 1)))


def _make_epoch_timer(tf):
    """Callback que registra o instante de fim de cada época.

    Motivo: chamar ``fit(epochs=1)`` em laço retraça a ``tf.function`` a cada
    chamada (o Keras recompila quando o número de passos muda). Um único
    ``fit(epochs=N)`` com callback mede o mesmo caminho de código que o usuário
    executa de verdade, sem custo de retraçado entre épocas.
    """

    class _EpochTimer(tf.keras.callbacks.Callback):
        def __init__(self) -> None:
            super().__init__()
            self.starts: list[float] = []
            self.ends: list[float] = []
            self.history_rows: list[dict] = []

        def on_epoch_begin(self, epoch, logs=None):  # noqa: ARG002
            self.starts.append(time.perf_counter())

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            self.ends.append(time.perf_counter())
            self.history_rows.append(
                {
                    "epoch": int(epoch) + 1,
                    "loss": float(logs.get("loss", float("nan"))),
                    "accuracy": float(logs.get("accuracy", float("nan"))),
                    "val_loss": float(logs.get("val_loss", float("nan"))),
                    "val_accuracy": float(logs.get("val_accuracy", float("nan"))),
                }
            )

        def epoch_seconds(self) -> list[float]:
            return [end - start for start, end in zip(self.starts, self.ends, strict=True)]

    return _EpochTimer()


def _one_repetition(
    tf,
    model_module,
    tf_device: str,
    x_train,
    y_train,
    x_val,
    y_val,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    warmup_batches: int,
    model_cfg: dict,
    deterministic_ops: bool,
) -> dict:
    """Treina uma vez do zero e devolve os tempos e métricas medidas.

    Estrutura de medição:

    1. ``fit(epochs=1)`` sobre o conjunto completo — **aquecimento**, descartado.
       Usa exatamente os mesmos dados e o mesmo ``validation_data`` do laço
       medido, garantindo que a ``tf.function`` e as variáveis de slot do Adam
       já existam antes do cronômetro.
    2. ``fit(epochs=N)`` com callback — **medido**, sem retraçado entre épocas.

    Consequência documentada: o modelo treina N+1 épocas no total (a de
    aquecimento é descartada do tempo e das métricas). Todos os cenários fazem o
    mesmo, então a comparação entre dispositivos permanece simétrica.
    """
    # Semente antes de construir o modelo: inicialização de pesos idêntica.
    utils.set_seed(tf, seed, deterministic_ops=deterministic_ops)
    model = model_module.build_cnn(
        tf,
        conv_filters=tuple(model_cfg.get("conv_filters", (32, 64))),
        dense_units=int(model_cfg.get("dense_units", 128)),
        dropout=float(model_cfg.get("dropout", 0.3)),
        learning_rate=learning_rate,
    )

    # 1) Aquecimento — mesmos dados, mesmas formas, mesmo validation_data.
    warmup_seconds = 0.0
    if warmup_batches > 0:
        start = time.perf_counter()
        with tf.device(tf_device):
            model.fit(
                x_train,
                y_train,
                validation_data=(x_val, y_val),
                epochs=1,
                batch_size=batch_size,
                verbose=0,
            )
        warmup_seconds = time.perf_counter() - start

    # 2) Medição — um único fit, cronometrado por época via callback.
    timer = _make_epoch_timer(tf)
    total_start = time.perf_counter()
    with tf.device(tf_device):
        model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=0,
            callbacks=[timer],
        )
    total_seconds = time.perf_counter() - total_start

    epoch_seconds = timer.epoch_seconds()
    history = [
        {**row, "epoch_seconds": round(seconds, 4)}
        for row, seconds in zip(timer.history_rows, epoch_seconds, strict=True)
    ]
    for record in history:
        print(
            f"[train]   época {record['epoch']}/{epochs} "
            f"loss={record['loss']:.4f} acc={record['accuracy']:.4f} "
            f"val_acc={record['val_accuracy']:.4f} "
            f"tempo={record['epoch_seconds']:.3f}s",
            flush=True,
        )

    steady_seconds = sum(epoch_seconds[1:]) if len(epoch_seconds) > 1 else None

    return {
        "model": model,
        "history": history,
        "warmup_seconds": round(warmup_seconds, 4),
        "total_train_seconds": round(total_seconds, 4),
        "epoch_seconds": [round(value, 4) for value in epoch_seconds],
        "steady_state_seconds": round(steady_seconds, 4) if steady_seconds else None,
        "steady_state_mean_epoch_seconds": (
            round(steady_seconds / len(epoch_seconds[1:]), 4) if steady_seconds else None
        ),
        "final_metrics": {
            "loss": history[-1]["loss"],
            "accuracy": history[-1]["accuracy"],
            "val_loss": history[-1]["val_loss"],
            "val_accuracy": history[-1]["val_accuracy"],
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # 1) Dispositivo ANTES do import do TensorFlow.
    device = utils.configure_device_env(args.device)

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
    repeats = _resolve_repeats(args.repeats, config)
    warmup_batches = (
        args.warmup_batches
        if args.warmup_batches is not None
        else int(config.get("warmup_batches", 0))
    )
    data_dir = utils.resolve_path(config.get("data_dir", "data"))
    model_cfg = config.get("model", {})

    # 3) Threads e runtime.
    threads, threads_source = utils.resolve_threads(args.threads, config)
    utils.set_seed(tf, seed, deterministic_ops=args.deterministic_ops)
    tf_device = utils.resolve_tf_device(tf, device)
    utils.setup_tensorflow_runtime(
        tf, gpus_expected=tf_device.startswith("/GPU"), threads=threads
    )

    print(f"[train] tensorflow={tf.__version__} device={tf_device}", flush=True)
    print(f"[train] threads={threads} (origem: {threads_source})", flush=True)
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

    out_dir = (
        utils.resolve_path(args.out_dir)
        if args.out_dir
        else utils.project_root()
        / "results"
        / f"{device}-{time.strftime('%Y%m%d-%H%M%S')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or out_dir.name

    # 5) Repetições medidas.
    repetitions: list[dict] = []
    last_model = None
    for rep in range(1, repeats + 1):
        print(f"[train] === repetição {rep}/{repeats} ===", flush=True)
        result = _one_repetition(
            tf,
            model_module,
            tf_device,
            x_train,
            y_train,
            x_val,
            y_val,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
            warmup_batches=warmup_batches,
            model_cfg=model_cfg,
            deterministic_ops=args.deterministic_ops,
        )
        last_model = result.pop("model")
        repetitions.append({"repetition": rep, **result})
        print(
            f"[train] repetição {rep}: total={result['total_train_seconds']:.3f}s "
            f"estacionário={result['steady_state_seconds']}s",
            flush=True,
        )

    # 6) Agregação por mediana: um pico de contenção não desloca a conclusão.
    totals = [rep["total_train_seconds"] for rep in repetitions]
    steady_values = [
        rep["steady_state_seconds"]
        for rep in repetitions
        if rep["steady_state_seconds"] is not None
    ]
    medians = {
        "total_train_seconds": round(statistics.median(totals), 4),
        "total_train_seconds_min": round(min(totals), 4),
        "total_train_seconds_max": round(max(totals), 4),
        "steady_state_seconds": (
            round(statistics.median(steady_values), 4) if steady_values else None
        ),
        "steady_state_mean_epoch_seconds": (
            round(
                statistics.median(
                    rep["steady_state_mean_epoch_seconds"]
                    for rep in repetitions
                    if rep["steady_state_mean_epoch_seconds"] is not None
                ),
                4,
            )
            if steady_values
            else None
        ),
        "mean_epoch_seconds": round(
            statistics.median(
                rep["total_train_seconds"] / epochs for rep in repetitions
            ),
            4,
        ),
    }

    # 7) Métricas de hardware pós-treino.
    gpu_peak_mb = None
    if tf_device.startswith("/GPU"):
        try:
            info = tf.config.experimental.get_memory_info("GPU:0")
            gpu_peak_mb = round(info.get("peak", 0) / (1024**2), 2)
        except Exception:  # noqa: BLE001 - métrica opcional, não deve falhar o job
            gpu_peak_mb = None

    # 8) Persistência.
    model_path = out_dir / "model.keras"
    last_model.save(model_path)

    metadata = utils.collect_metadata(device)
    metadata.update(
        {
            "run_name": run_name,
            "device_used": tf_device,
            "model": {
                "name": last_model.name,
                "conv_filters": list(model_cfg.get("conv_filters", (32, 64))),
                "dense_units": int(model_cfg.get("dense_units", 128)),
                "dropout": float(model_cfg.get("dropout", 0.3)),
                "parameters": model_module.count_parameters(last_model),
            },
            "hyperparameters": {
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "seed": seed,
                "repeats": repeats,
                "warmup_batches": warmup_batches,
                "threads": threads,
                "threads_source": threads_source,
                "deterministic_ops": bool(args.deterministic_ops),
                "train_samples": int(x_train.shape[0]),
                "validation_samples": int(x_val.shape[0]),
                "limit_train": args.limit_train,
                "limit_val": args.limit_val,
            },
            "timing": {**medians, "repetitions": repetitions},
            "gpu_peak_memory_mb": gpu_peak_mb,
            "final_metrics": repetitions[-1]["final_metrics"],
            "final_metrics_median": {
                key: round(
                    statistics.median(rep["final_metrics"][key] for rep in repetitions),
                    6,
                )
                for key in ("loss", "accuracy", "val_loss", "val_accuracy")
            },
        }
    )

    utils.json_dump(out_dir / "history.json", repetitions)
    utils.json_dump(out_dir / "metadata.json", metadata)
    utils.json_dump(out_dir / "config.json", config)
    (out_dir / "model_summary.txt").write_text(
        model_module.model_summary_text(tf, last_model), encoding="utf-8"
    )

    print(f"[train] modelo salvo em {model_path}", flush=True)
    print(
        f"[train] total mediano: {medians['total_train_seconds']:.3f}s "
        f"(min {medians['total_train_seconds_min']:.3f}s / "
        f"max {medians['total_train_seconds_max']:.3f}s, n={repeats})",
        flush=True,
    )
    if medians["steady_state_seconds"] is not None:
        print(
            f"[train] regime estacionário (épocas 2..{epochs}): "
            f"{medians['steady_state_seconds']:.3f}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
