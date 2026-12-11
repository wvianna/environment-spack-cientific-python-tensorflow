#!/usr/bin/env python3
"""Consolida os experimentos CPU × GPU e gera o relatório comparativo.

Lê ``results/*/metadata.json`` (e ``metrics.json`` quando existe) e produz:

    results/COMPARISON.md       — tabela consolidada + speedup
    results/comparison/*.png    — curvas de perda/acurácia, tempos, speedup

Regra: o relatório só usa números efetivamente medidos. Se faltar um cenário,
ele aparece como ausente na tabela — nunca é estimado.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import utils  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compara resultados CPU × GPU.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out", default=None, help="Markdown de saída.")
    parser.add_argument(
        "--include",
        nargs="*",
        default=None,
        help="Nomes de subdiretórios a incluir (default: todos com metadata.json).",
    )
    return parser.parse_args(argv)


def collect(results_dir: Path, include: list[str] | None) -> list[dict]:
    runs: list[dict] = []
    for metadata_path in sorted(results_dir.glob("*/metadata.json")):
        run_dir = metadata_path.parent
        if include and run_dir.name not in include:
            continue
        metadata = utils.json_load(metadata_path)
        metrics_path = run_dir / "metrics.json"
        metrics = utils.json_load(metrics_path) if metrics_path.exists() else None
        history_path = run_dir / "history.json"
        history = utils.json_load(history_path) if history_path.exists() else []

        runs.append(
            {
                "run": run_dir.name,
                "dir": run_dir,
                "metadata": metadata,
                "metrics": metrics,
                "history": history,
            }
        )
    return runs


def classify(run: dict) -> str:
    """Rótulo curto do cenário a partir do dispositivo realmente usado."""
    device = run["metadata"].get("device_used", "?")
    partition = (run["metadata"].get("slurm") or {}).get("partition") or "-"
    node = run["metadata"].get("node", "?")
    if device.startswith("/GPU"):
        return f"C — GPU ({node}, partição {partition})"
    if partition == "gpu":
        return f"B — CPU no nó GPU ({node})"
    return f"A — CPU ({node}, partição {partition})"


def table_rows(runs: list[dict]) -> list[dict]:
    rows = []
    for run in runs:
        metadata = run["metadata"]
        timing = metadata.get("timing", {})
        hyper = metadata.get("hyperparameters", {})
        # Soma das épocas 2..N: exclui o custo de compilação/retraçado da época 1,
        # que no GPU é desproporcional e distorce a comparação.
        steady = sum(
            record["epoch_seconds"]
            for record in run["history"]
            if record.get("epoch") and record["epoch"] > 1
        )
        rows.append(
            {
                "run": run["run"],
                "scenario": classify(run),
                "device": metadata.get("device_used", "?"),
                "node": metadata.get("node", "?"),
                "partition": (metadata.get("slurm") or {}).get("partition") or "-",
                "job_id": (metadata.get("slurm") or {}).get("job_id") or "-",
                "gpu": (metadata.get("gpus_nvidia_smi") or [{}])[0].get("name", "-")
                if metadata.get("gpus_nvidia_smi")
                else "-",
                "epochs": hyper.get("epochs"),
                "batch_size": hyper.get("batch_size"),
                "train_samples": hyper.get("train_samples"),
                "limit_train": hyper.get("limit_train"),
                "total_seconds": timing.get("total_train_seconds"),
                "mean_epoch_seconds": timing.get("mean_epoch_seconds"),
                "epochs_2_on_seconds": round(steady, 4) if steady else None,
                "final_val_accuracy": metadata.get("final_metrics", {}).get(
                    "val_accuracy"
                ),
                "test_accuracy": (run["metrics"] or {}).get("accuracy"),
                "gpu_peak_mb": metadata.get("gpu_peak_memory_mb"),
                "tf": (metadata.get("versions") or {}).get("tensorflow"),
                "cuda": (metadata.get("versions") or {}).get("cuda_build"),
                "cudnn": (metadata.get("versions") or {}).get("cudnn_build"),
            }
        )
    return rows


def speedups(rows: list[dict]) -> dict[str, float | None]:
    """Speedup = tempo_CPU / tempo_GPU, **apenas entre execuções comparáveis**.

    Duas execuções só entram na mesma razão se tiverem o mesmo número de
    épocas, o mesmo batch size e o mesmo número de amostras de treino. Sem essa
    verificação, um smoke test (2 000 amostras) viraria "CPU mais rápida" e
    produziria um speedup sem significado.

    Devolve também o speedup de regime estacionário, que ignora a época 1 —
    nela o TensorFlow ainda compila/retraça o grafo, e no GPU esse custo é
    desproporcional.
    """
    # 1. Só execuções completas e não reduzidas são candidatas.
    eligible: list[dict] = []
    excluded: list[dict] = []
    for row in rows:
        if not row.get("total_seconds"):
            excluded.append({"run": row["run"], "reason": "sem tempo registrado"})
            continue
        if row.get("limit_train"):
            excluded.append(
                {
                    "run": row["run"],
                    "reason": f"amostras reduzidas (limit_train={row['limit_train']})",
                }
            )
            continue
        eligible.append(row)

    # 2. Agrupa por configuração de treino idêntica.
    groups: dict[tuple, dict[str, list[dict]]] = {}
    for row in eligible:
        key = (row.get("epochs"), row.get("batch_size"), row.get("train_samples"))
        bucket = groups.setdefault(key, {"cpu": [], "gpu": []})
        if str(row["device"]).startswith("/GPU"):
            bucket["gpu"].append(row)
        else:
            bucket["cpu"].append(row)

    # 3. Só vale o grupo que tem os dois dispositivos.
    usable = {k: v for k, v in groups.items() if v["cpu"] and v["gpu"]}
    if not usable:
        for key, bucket in groups.items():
            for row in bucket["cpu"] + bucket["gpu"]:
                excluded.append(
                    {
                        "run": row["run"],
                        "reason": "nenhum par CPU/GPU com a mesma configuração",
                    }
                )
        return {
            "speedup": None,
            "cpu_seconds": None,
            "gpu_seconds": None,
            "excluded": excluded,
        }

    # 4. Média dos speedups por grupo comparável.
    cpu_all: list[float] = []
    gpu_all: list[float] = []
    cpu_steady: list[float] = []
    gpu_steady: list[float] = []
    per_group = []
    for key, bucket in usable.items():
        cpu_times = [r["total_seconds"] for r in bucket["cpu"]]
        gpu_times = [r["total_seconds"] for r in bucket["gpu"]]
        cpu_all.extend(cpu_times)
        gpu_all.extend(gpu_times)
        cpu_steady.extend(r["epochs_2_on_seconds"] for r in bucket["cpu"] if r.get("epochs_2_on_seconds"))
        gpu_steady.extend(r["epochs_2_on_seconds"] for r in bucket["gpu"] if r.get("epochs_2_on_seconds"))
        per_group.append(
            {
                "epochs": key[0],
                "batch_size": key[1],
                "train_samples": key[2],
                "cpu_runs": [r["run"] for r in bucket["cpu"]],
                "gpu_runs": [r["run"] for r in bucket["gpu"]],
                "speedup": round(min(cpu_times) / min(gpu_times), 3),
            }
        )

    cpu_best = min(cpu_all)
    gpu_best = min(gpu_all)
    result: dict = {
        "speedup": round(cpu_best / gpu_best, 3),
        "cpu_seconds": cpu_best,
        "gpu_seconds": gpu_best,
        "delta_percent": round((gpu_best - cpu_best) / cpu_best * 100, 2),
        "per_group": per_group,
        "excluded": excluded,
    }
    if cpu_steady and gpu_steady:
        result["steady_state"] = {
            "speedup": round(min(cpu_steady) / min(gpu_steady), 3),
            "cpu_seconds": round(min(cpu_steady), 4),
            "gpu_seconds": round(min(gpu_steady), 4),
        }
    return result


def plot(runs: list[dict], out_dir: Path) -> list[Path]:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    with_history = [run for run in runs if run["history"]]
    if with_history:
        fig, ax = plt.subplots(figsize=(7, 4))
        for run in with_history:
            epochs = [record["epoch"] for record in run["history"]]
            ax.plot(
                epochs,
                [record["loss"] for record in run["history"]],
                marker="o",
                label=f"{run['run']} (treino)",
            )
            ax.plot(
                epochs,
                [record["val_loss"] for record in run["history"]],
                marker="s",
                linestyle="--",
                label=f"{run['run']} (validação)",
            )
        ax.set_xlabel("época")
        ax.set_ylabel("perda (entropia cruzada)")
        ax.set_title("Evolução da função de perda")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = out_dir / "loss_curves.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        written.append(path)

        fig, ax = plt.subplots(figsize=(7, 4))
        for run in with_history:
            epochs = [record["epoch"] for record in run["history"]]
            ax.plot(
                epochs,
                [record["accuracy"] for record in run["history"]],
                marker="o",
                label=f"{run['run']} (treino)",
            )
            ax.plot(
                epochs,
                [record["val_accuracy"] for record in run["history"]],
                marker="s",
                linestyle="--",
                label=f"{run['run']} (validação)",
            )
        ax.set_xlabel("época")
        ax.set_ylabel("acurácia")
        ax.set_ylim(0.8, 1.005)
        ax.set_title("Evolução da acurácia")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = out_dir / "accuracy_curves.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        written.append(path)

    timed = [
        run
        for run in runs
        if run["metadata"].get("timing", {}).get("total_train_seconds")
        and not run["metadata"].get("hyperparameters", {}).get("limit_train")
    ]
    if timed:
        fig, ax = plt.subplots(figsize=(7, 4))
        labels = [run["run"] for run in timed]
        values = [
            run["metadata"]["timing"]["total_train_seconds"] for run in timed
        ]
        colors = [
            "tab:orange" if run["metadata"].get("device_used", "").startswith("/GPU")
            else "tab:blue"
            for run in timed
        ]
        ax.bar(labels, values, color=colors)
        for index, value in enumerate(values):
            ax.text(index, value, f"{value:.1f}s", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("tempo total de treinamento (s)")
        ax.set_title("Tempo de treinamento por cenário")
        ax.tick_params(axis="x", labelrotation=15)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path = out_dir / "training_time.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        written.append(path)

    summary = speedups(table_rows(runs))
    if summary.get("speedup"):
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        ax.bar(
            ["CPU (melhor)", "GPU"],
            [summary["cpu_seconds"], summary["gpu_seconds"]],
            color=["tab:blue", "tab:orange"],
        )
        ax.set_ylabel("tempo total (s)")
        ax.set_title(f"Speedup GPU = {summary['speedup']:.2f}×")
        for index, value in enumerate([summary["cpu_seconds"], summary["gpu_seconds"]]):
            ax.text(index, value, f"{value:.1f}s", ha="center", va="bottom", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path = out_dir / "speedup.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        written.append(path)

    return written


def render_markdown(rows: list[dict], summary: dict, figures: list[Path]) -> str:
    lines = [
        "# Comparação CPU × GPU — MNIST / TensorFlow",
        "",
        "> Gerado automaticamente por `scripts/compare_results.py` a partir dos",
        "> `metadata.json` e `metrics.json` de cada execução. Nenhum número é estimado.",
        "",
        f"Gerado em: {utils.now_iso()}",
        "",
        "## Tabela consolidada",
        "",
        "| Execução | Cenário | Dispositivo | Nó | Partição | Job | GPU | Épocas | Batch | "
        "Tempo total (s) | Tempo/época (s) | Acurácia val | Acurácia teste |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        def fmt(value, digits=3):
            return "-" if value is None else f"{value:.{digits}f}"

        lines.append(
            "| {run} | {scenario} | {device} | {node} | {partition} | {job_id} | {gpu} | "
            "{epochs} | {batch_size} | {total} | {mean_epoch} | {val_acc} | {test_acc} |".format(
                run=row["run"],
                scenario=row["scenario"],
                device=row["device"],
                node=row["node"],
                partition=row["partition"],
                job_id=row["job_id"],
                gpu=row["gpu"],
                epochs=row["epochs"],
                batch_size=row["batch_size"],
                total=fmt(row["total_seconds"], 2),
                mean_epoch=fmt(row["mean_epoch_seconds"], 3),
                val_acc=fmt(row["final_val_accuracy"], 4),
                test_acc=fmt(row["test_accuracy"], 4),
            )
        )

    lines += ["", "## Speedup", ""]
    if summary.get("speedup"):
        lines += [
            "Calculado apenas entre execuções com **mesmas épocas, mesmo batch size e",
            "mesmo número de amostras de treino**. Execuções incompatíveis são listadas",
            "na seção *Execuções excluídas* e não entram na razão.",
            "",
            "$$ \\text{Speedup} = \\frac{T_{CPU}}{T_{GPU}} = "
            f"\\frac{{{summary['cpu_seconds']:.2f}}}{{{summary['gpu_seconds']:.2f}}} "
            f"= {summary['speedup']:.2f}\\times $$",
            "",
            f"- Diferença percentual de tempo (GPU vs melhor CPU): "
            f"**{summary['delta_percent']:+.2f}%**",
        ]
        steady = summary.get("steady_state")
        if steady:
            lines += [
                "",
                "### Regime estacionário (épocas 2 em diante)",
                "",
                "A época 1 inclui compilação e retraçado do grafo, custo que no GPU é",
                "desproporcional. Excluí-la mostra o desempenho de regime:",
                "",
                "$$ S_{est} = "
                f"\\frac{{{steady['cpu_seconds']:.2f}}}{{{steady['gpu_seconds']:.2f}}} "
                f"= {steady['speedup']:.2f}\\times $$",
            ]
        if summary.get("per_group"):
            lines += ["", "### Grupos comparáveis", "",
                      "| Épocas | Batch | Amostras de treino | Execuções CPU | Execuções GPU | Speedup |",
                      "|---|---|---|---|---|---|"]
            for group in summary["per_group"]:
                lines.append(
                    f"| {group['epochs']} | {group['batch_size']} | {group['train_samples']} | "
                    f"{', '.join(group['cpu_runs'])} | {', '.join(group['gpu_runs'])} | "
                    f"{group['speedup']:.2f}× |"
                )
    else:
        lines.append(
            "Speedup não calculado: é necessária ao menos uma execução em CPU e uma "
            "em GPU **com a mesma configuração de treino** e `timing.total_seconds` "
            "registrado."
        )

    excluded = summary.get("excluded") or []
    if excluded:
        lines += [
            "",
            "### Execuções excluídas da comparação de tempo",
            "",
            "| Execução | Motivo |",
            "|---|---|",
        ]
        for item in excluded:
            lines.append(f"| {item['run']} | {item['reason']} |")

    if figures:
        lines += ["", "## Figuras", ""]
        for figure in figures:
            lines.append(f"![{figure.stem}]({figure.relative_to(figure.parent.parent)})")

    lines += [
        "",
        "## Como interpretar",
        "",
        "- O speedup compara **tempo total de treino**, não o tempo de um único kernel.",
        "- Tempos incluem validação ao final de cada época.",
        "- Cenários com número de amostras diferente (ex.: smoke test) não são comparáveis.",
        "- GPU mais rápida não é regra: modelos minúsculos, batch pequeno e custo de",
        "  transferência CPU→GPU podem favorecer a CPU.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results_dir = utils.resolve_path(args.results_dir)
    runs = collect(results_dir, args.include)
    if not runs:
        raise SystemExit(
            f"ERRO: nenhum metadata.json encontrado em {results_dir}. "
            "Execute ao menos um treinamento."
        )

    rows = table_rows(runs)
    summary = speedups(rows)
    figures = plot(runs, results_dir / "comparison")

    out_path = utils.resolve_path(args.out) if args.out else results_dir / "COMPARISON.md"
    out_path.write_text(render_markdown(rows, summary, figures), encoding="utf-8")
    utils.json_dump(results_dir / "comparison" / "summary.json", {"rows": rows, "speedup": summary})

    print(f"[compare] {len(runs)} execuções analisadas")
    for row in rows:
        print(
            f"[compare] {row['run']}: {row['device']} {row['total_seconds']}s "
            f"val_acc={row['final_val_accuracy']}"
        )
    if summary.get("speedup"):
        print(f"[compare] speedup CPU/GPU = {summary['speedup']:.2f}x")
    print(f"[compare] relatório: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
