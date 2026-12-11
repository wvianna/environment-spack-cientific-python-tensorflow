#!/usr/bin/env python3
"""Sanidade da instalação: Python, TensorFlow e dispositivos visíveis.

Este script responde "o TensorFlow existe e enxerga o quê?" — não prova que a
GPU foi *usada*. Para isso existe ``check_gpu.py``.

Uso:
    python scripts/check_tensorflow.py [--device cpu|gpu|auto]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import utils  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Checa a instalação do TensorFlow.")
    parser.add_argument("--device", default="auto", choices=["cpu", "gpu", "auto"])
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    device = utils.configure_device_env(args.device)

    import tensorflow as tf  # noqa: PLC0415

    build_info = tf.sysconfig.get_build_info()
    physical = tf.config.list_physical_devices()
    gpus = tf.config.list_physical_devices("GPU")

    print("=== Python ===")
    print(f"  executável : {sys.executable}")
    print(f"  versão     : {sys.version.split()[0]}")
    print("=== TensorFlow ===")
    print(f"  versão     : {tf.__version__}")
    print(f"  Keras      : {tf.keras.__version__}")
    print(f"  build CUDA : {build_info.get('is_cuda_build')}")
    print(f"  CUDA build : {build_info.get('cuda_version')}")
    print(f"  cuDNN build: {build_info.get('cudnn_version')}")
    print("=== Dispositivos ===")
    print(f"  solicitado : {device}")
    print(f"  físicos    : {[f'{d.device_type}:{d.name}' for d in physical]}")
    print(f"  GPUs       : {[d.name for d in gpus] or 'nenhuma'}")
    print(f"  CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")

    checks = {
        "python_ok": True,
        "tensorflow_importado": True,
        "keras_disponivel": hasattr(tf, "keras"),
        "dispositivo_cpu_disponivel": any(
            d.device_type == "CPU" for d in physical
        ),
        "gpu_detectada": bool(gpus),
        "gpu_solicitada_e_ausente": device == "gpu" and not gpus,
    }
    checks["status"] = "PASS" if not checks["gpu_solicitada_e_ausente"] else "FAIL"

    if checks["status"] == "FAIL":
        print("\nRESULTADO: FALHOU — GPU solicitada e não detectada.")
    else:
        print(f"\nRESULTADO: OK ({'GPU' if gpus else 'somente CPU'} disponível)")

    if args.json_out:
        payload = {
            "checks": checks,
            "build_info": build_info,
            "physical_devices": [f"{d.device_type}:{d.name}" for d in physical],
            "device_requested": device,
            "metadata": utils.collect_metadata(device),
        }
        utils.json_dump(utils.resolve_path(args.json_out), payload)
        print(f"[check] JSON em {args.json_out}")

    return 0 if checks["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
