#!/usr/bin/env python3
"""Baixa e prepara o MNIST localmente, de forma reproduzível.

Por que não usar ``tf.keras.datasets.mnist.load_data()`` direto nos scripts de
treino? Porque ele baixa da Internet na primeira chamada — e, neste cluster,
**apenas o nó de gerenciamento (mgt1) tem rota externa**. Os nós de CPU
(``bartolomeu-dias``, ``vasco-da-gama``) e o nó GPU (``pedro-alvares-cabral``)
não têm. Por isso o download acontece uma única vez, em ``mgt1``, e o
resultado vai para ``data/mnist.npz``, que fica em ``/home`` (NFS) e por isso
é visível de qualquer nó.

Este script se recusa a rodar dentro de uma alocação Slurm, a menos que
``--allow-compute-node-download`` seja passado explicitamente.

Divisão produzida (fixa e documentada):

    60000 imagens de treino do MNIST
      ├── 50000 -> train  (ajuste dos pesos)
      └── 10000 -> val    (seleção/monitoramento)
    10000 imagens de teste do MNIST
      └── test            (avaliação final, intocado no treino)
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import utils  # noqa: E402

SOURCE_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"

# SHA-256 do arquivo publicado pelo time do TensorFlow/Keras. Se o hash não
# bater, o script aborta: um dataset trocado invalidaria a comparação.
EXPECTED_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"

VAL_SIZE = 10000
SEED = 1234


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepara o MNIST localmente.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--force", action="store_true", help="Refaz o download mesmo se já existir."
    )
    parser.add_argument(
        "--source-url",
        default=SOURCE_URL,
        help="URL alternativa (mirror) do mnist.npz.",
    )
    parser.add_argument(
        "--skip-checksum",
        action="store_true",
        help="Não valida o SHA-256 (use apenas com mirror próprio).",
    )
    parser.add_argument(
        "--allow-compute-node-download",
        action="store_true",
        help=(
            "Permite baixar de dentro de uma alocação Slurm. Por padrão o "
            "script recusa: os nós de cálculo não têm rota externa e o "
            "download deve ser feito uma vez, em mgt1."
        ),
    )
    return parser.parse_args(argv)


def _inside_slurm_allocation() -> bool:
    """True quando o processo roda dentro de um job/alocação do Slurm."""
    return bool(os.environ.get("SLURM_JOB_ID")) or bool(
        os.environ.get("SLURMD_NODENAME")
    )


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".part")
    print(f"[data] baixando {url}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as response, open(temporary, "wb") as out:
        while chunk := response.read(1024 * 256):
            out.write(chunk)
    temporary.replace(destination)
    print(f"[data] salvo em {destination}", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import numpy as np  # noqa: PLC0415

    data_dir = utils.resolve_path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_dir / "raw" / "mnist.npz"
    final_path = data_dir / "mnist.npz"

    needs_download = args.force or not raw_path.exists()

    if needs_download and _inside_slurm_allocation() and not args.allow_compute_node_download:
        raise SystemExit(
            "ERRO: tentativa de baixar dados dentro de uma alocação Slurm.\n"
            f"  job_id={os.environ.get('SLURM_JOB_ID')} "
            f"nó={os.environ.get('SLURMD_NODENAME', '?')}\n"
            "  Somente o nó de gerenciamento (mgt1) tem acesso à Internet.\n"
            "  Prepare os dados uma vez, no nó de login:\n"
            "      cd envs/tensorflow-hpc && "
            "python scripts/prepare_data.py --data-dir data\n"
            "  Os jobs passam a ler data/mnist.npz via NFS, sem download."
        )

    if needs_download:
        download(args.source_url, raw_path)
    else:
        print(f"[data] usando cache {raw_path}", flush=True)

    checksum = sha256_of(raw_path)
    print(f"[data] sha256 = {checksum}", flush=True)
    if not args.skip_checksum and EXPECTED_SHA256 and checksum != EXPECTED_SHA256:
        raise SystemExit(
            "ERRO: SHA-256 do mnist.npz não confere.\n"
            f"  esperado: {EXPECTED_SHA256}\n  obtido:   {checksum}\n"
            "Um dataset diferente invalidaria a comparação CPU × GPU."
        )

    with np.load(raw_path) as archive:
        x_train_full = archive["x_train"]
        y_train_full = archive["y_train"]
        x_test = archive["x_test"]
        y_test = archive["y_test"]

    # Embaralhamento com semente fixa antes do corte: garante que train e val
    # tenham a mesma distribuição de classes em qualquer máquina.
    rng = np.random.default_rng(SEED)
    order = rng.permutation(x_train_full.shape[0])
    x_train_full = x_train_full[order]
    y_train_full = y_train_full[order]

    x_val, y_val = x_train_full[:VAL_SIZE], y_train_full[:VAL_SIZE]
    x_train, y_train = x_train_full[VAL_SIZE:], y_train_full[VAL_SIZE:]

    np.savez_compressed(
        final_path,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
    )

    metadata = {
        "created_at": utils.now_iso(),
        "source_url": args.source_url,
        "raw_file": str(raw_path),
        "raw_sha256": checksum,
        "expected_sha256": EXPECTED_SHA256,
        "file": str(final_path),
        "split_seed": SEED,
        "shuffle": True,
        "download_node": os.environ.get("SLURMD_NODENAME") or "mgt1 (login)",
        "offline_compute_nodes": True,
        "normalization": "float32 / 255.0 no carregamento (src/data.py)",
        "splits": {
            "train": int(x_train.shape[0]),
            "val": int(x_val.shape[0]),
            "test": int(x_test.shape[0]),
        },
        "image_shape": [28, 28, 1],
        "classes": 10,
        "provenance": "MNIST (LeCun et al.) distribuído pelo TensorFlow/Keras",
    }
    utils.json_dump(data_dir / "metadata.json", metadata)

    print(
        f"[data] train={x_train.shape[0]} val={x_val.shape[0]} "
        f"test={x_test.shape[0]} -> {final_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
