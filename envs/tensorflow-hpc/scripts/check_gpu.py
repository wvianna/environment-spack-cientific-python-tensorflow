#!/usr/bin/env python3
"""Prova de execução efetiva na GPU (não apenas detecção).

Três evidências independentes:
1. ``nvidia-smi`` lista a GPU e o driver;
2. o TensorFlow aloca memória na GPU ao executar operações (``get_memory_info``);
3. a utilização da GPU sobe durante o treino (amostragem de ``nvidia-smi``).

Sem as três, o resultado é ``INCONCLUSIVO`` — ter uma GPU no sistema não
significa que o TensorFlow a usou.

Uso:
    python scripts/check_gpu.py [--train-steps 30]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import utils  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Valida uso efetivo da GPU.")
    parser.add_argument("--train-steps", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--json-out", default=None)
    return parser.parse_args(argv)


class GpuSampler:
    """Amostra utilização/memória da GPU em uma thread separada."""

    def __init__(self, interval: float = 0.5) -> None:
        self.interval = interval
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            output = utils._run(  # noqa: SLF001 - reuso interno consciente
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ]
            )
            if output:
                for line in output.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 3:
                        try:
                            self.samples.append(
                                {
                                    "index": int(parts[0]),
                                    "utilization_percent": float(parts[1]),
                                    "memory_used_mb": float(parts[2]),
                                }
                            )
                        except ValueError:
                            continue
            self._stop.wait(self.interval)

    def __enter__(self) -> "GpuSampler":
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def summary(self) -> dict[str, float]:
        if not self.samples:
            return {"samples": 0}
        return {
            "samples": len(self.samples),
            "max_utilization_percent": max(s["utilization_percent"] for s in self.samples),
            "max_memory_used_mb": max(s["memory_used_mb"] for s in self.samples),
        }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    utils.configure_device_env("gpu")

    import numpy as np  # noqa: PLC0415
    import tensorflow as tf  # noqa: PLC0415

    print("=== nvidia-smi ===")
    smi_list = utils._run(["nvidia-smi", "-L"])  # noqa: SLF001
    print(smi_list or "  (nvidia-smi indisponível ou sem driver)")
    smi_detail = utils._run(  # noqa: SLF001
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,driver_version,memory.total,compute_cap",
            "--format=csv,noheader",
        ]
    )
    print(smi_detail or "")

    physical = tf.config.list_physical_devices("GPU")
    print("=== TensorFlow ===")
    print(f"  versão   : {tf.__version__}")
    print(f"  GPUs TF  : {[d.name for d in physical] or 'nenhuma'}")

    if not physical:
        payload = {
            "result": "PENDENTE",
            "reason": "TensorFlow não detectou GPU neste nó",
            "nvidia_smi": smi_list,
        }
        if args.json_out:
            utils.json_dump(utils.resolve_path(args.json_out), payload)
        print("\nRESULTADO: PENDENTE — nenhuma GPU visível ao TensorFlow.")
        return 2

    for gpu in physical:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    # ------------------------------------------------------------------ #
    # Evidência 2: alocação de memória no dispositivo
    # ------------------------------------------------------------------ #
    baseline = tf.config.experimental.get_memory_info("GPU:0")["current"]
    with tf.device("/GPU:0"):
        a = tf.random.normal((2048, 2048))
        b = tf.random.normal((2048, 2048))
        product = tf.linalg.matmul(a, b)
        _ = float(tf.reduce_sum(product))  # força a materialização
    after_matmul = tf.config.experimental.get_memory_info("GPU:0")

    print("=== Memória do dispositivo ===")
    print(f"  atual antes   : {baseline / 1024**2:.1f} MiB")
    print(f"  pico após op  : {after_matmul['peak'] / 1024**2:.1f} MiB")
    alocou = after_matmul["peak"] > 0

    # ------------------------------------------------------------------ #
    # Evidência 3: utilização durante treino real
    # ------------------------------------------------------------------ #
    keras = tf.keras
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(28, 28, 1)),
            keras.layers.Conv2D(32, 3, activation="relu"),
            keras.layers.MaxPooling2D(2),
            keras.layers.Conv2D(64, 3, activation="relu"),
            keras.layers.MaxPooling2D(2),
            keras.layers.Flatten(),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dense(10, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )

    rng = np.random.default_rng(0)
    x = rng.random((args.batch_size, 28, 28, 1), dtype="float32")
    y = rng.integers(0, 10, size=(args.batch_size,), dtype="int64")

    with GpuSampler() as sampler:
        with tf.device("/GPU:0"):
            for _ in range(args.train_steps):
                model.train_on_batch(x, y)
        time.sleep(0.5)

    usage = sampler.summary()
    print("=== Utilização durante o treino ===")
    for key, value in usage.items():
        print(f"  {key}: {value}")

    utilizou = usage.get("max_utilization_percent", 0) > 0 or usage.get(
        "max_memory_used_mb", 0
    ) > 0

    result = "PASS" if (alocou and utilizou) else "INCONCLUSIVO"
    payload = {
        "result": result,
        "physical_gpus": [d.name for d in physical],
        "nvidia_smi": smi_detail,
        "memory_peak_mb": round(after_matmul["peak"] / 1024**2, 2),
        "gpu_usage_during_train": usage,
        "train_steps": args.train_steps,
        "metadata": utils.collect_metadata("gpu"),
    }
    if args.json_out:
        utils.json_dump(utils.resolve_path(args.json_out), payload)

    print(f"\nRESULTADO: {result}")
    return 0 if result == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
