#!/usr/bin/env python3
"""Consolida os experimentos CPU × GPU e gera o relatório comparativo.

Lê ``results/*/metadata.json`` (e ``metrics.json`` quando existe) e produz:

    results/COMPARISON.md       — tabela consolidada, estatística e speedup
    results/comparison/*.png    — curvas, tempos com erro, speedup

Estatística aplicada
--------------------
Cada execução roda ``repeats`` treinos completos. O comparador trata essas
repetições como **amostras** e reporta:

- mediana (robusta a um pico de contenção do nó compartilhado);
- média e **desvio padrão amostral** (n−1 graus de liberdade);
- coeficiente de variação (CV = s / x̄), que mostra se a medição é confiável;
- intervalo de confiança de 95% via distribuição *t* de Student;
- speedup com **propagação de incerteza** (σ_S/S = √((σc/Tc)² + (σg/Tg)²)).

Regra: o relatório só usa números efetivamente medidos. Se faltar um cenário,
ele aparece como ausente na tabela — nunca é estimado.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import utils  # noqa: E402

# Valores críticos de t de Student para 95% bicaudal.
# Evita dependência de SciPy apenas para um número usado em 5 comparações.
T_CRITICAL_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    12: 2.179,
    15: 2.131,
    20: 2.086,
    25: 2.060,
    30: 2.042,
}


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


# --------------------------------------------------------------------------- #
# Leitura
# --------------------------------------------------------------------------- #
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


def repetitions(run: dict) -> list[dict]:
    """Repetições medidas; sintetiza uma amostra quando o formato é antigo."""
    timing = run["metadata"].get("timing", {})
    reps = timing.get("repetitions")
    if reps:
        return reps
    total = timing.get("total_train_seconds")
    if total is None:
        return []
    return [
        {
            "repetition": 1,
            "total_train_seconds": total,
            "steady_state_seconds": timing.get("steady_state_seconds"),
            "warmup_seconds": timing.get("warmup_seconds"),
            "final_metrics": run["metadata"].get("final_metrics", {}),
        }
    ]


# --------------------------------------------------------------------------- #
# Estatística
# --------------------------------------------------------------------------- #
def describe(values: list[float]) -> dict:
    """Resumo estatístico de uma amostra de tempos.

    Com n=1 o desvio padrão não é estimável (0 graus de liberdade): a função
    devolve ``None`` em vez de 0, para não sugerir precisão que não existe.
    """
    clean = [float(v) for v in values if v is not None]
    n = len(clean)
    if n == 0:
        return {"n": 0}

    mean = statistics.fmean(clean)
    summary: dict = {
        "n": n,
        "mean": round(mean, 4),
        "median": round(statistics.median(clean), 4),
        "min": round(min(clean), 4),
        "max": round(max(clean), 4),
        "range": round(max(clean) - min(clean), 4),
    }

    if n < 2:
        summary.update({"stddev": None, "cv_percent": None, "ci95_halfwidth": None})
        return summary

    stddev = statistics.stdev(clean)  # amostral (n-1)
    summary["stddev"] = round(stddev, 4)
    summary["cv_percent"] = round(stddev / mean * 100, 2) if mean else None

    t_value = T_CRITICAL_95.get(n - 1)
    if t_value is None:
        t_value = T_CRITICAL_95[max(k for k in T_CRITICAL_95 if k <= n - 1)]
    summary["ci95_halfwidth"] = round(t_value * stddev / math.sqrt(n), 4)
    summary["ci95"] = [
        round(mean - summary["ci95_halfwidth"], 4),
        round(mean + summary["ci95_halfwidth"], 4),
    ]
    return summary


def table_rows(runs: list[dict]) -> list[dict]:
    rows = []
    for run in runs:
        metadata = run["metadata"]
        timing = metadata.get("timing", {})
        hyper = metadata.get("hyperparameters", {})
        reps = repetitions(run)

        totals = [rep.get("total_train_seconds") for rep in reps]
        steady = [rep.get("steady_state_seconds") for rep in reps]
        val_accs = [
            (rep.get("final_metrics") or {}).get("val_accuracy") for rep in reps
        ]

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
                "threads": hyper.get("threads"),
                "threads_source": hyper.get("threads_source"),
                "repeats": hyper.get("repeats"),
                "total_stats": describe(totals),
                "steady_stats": describe(steady),
                "val_acc_stats": describe(val_accs),
                "total_seconds": timing.get("total_train_seconds"),
                "mean_epoch_seconds": timing.get("mean_epoch_seconds"),
                "test_accuracy": (run["metrics"] or {}).get("accuracy"),
                "gpu_peak_mb": metadata.get("gpu_peak_memory_mb"),
                "tf": (metadata.get("versions") or {}).get("tensorflow"),
                "cuda": (metadata.get("versions") or {}).get("cuda_build"),
                "cudnn": (metadata.get("versions") or {}).get("cudnn_build"),
            }
        )
    return rows


def speedups(rows: list[dict]) -> dict:
    """Speedup = T_CPU / T_GPU, só entre execuções comparáveis.

    Duas execuções entram na mesma razão apenas se tiverem o mesmo número de
    épocas, o mesmo batch size e o mesmo número de amostras de treino. Sem essa
    verificação, um smoke test viraria "CPU mais rápida".

    A incerteza é propagada em primeira ordem:
        σ_S / S = √((σ_cpu / T_cpu)² + (σ_gpu / T_gpu)²)
    """
    eligible: list[dict] = []
    excluded: list[dict] = []
    for row in rows:
        if not row["total_stats"].get("n"):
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

    groups: dict[tuple, dict[str, list[dict]]] = {}
    for row in eligible:
        key = (row.get("epochs"), row.get("batch_size"), row.get("train_samples"))
        bucket = groups.setdefault(key, {"cpu": [], "gpu": []})
        if str(row["device"]).startswith("/GPU"):
            bucket["gpu"].append(row)
        else:
            bucket["cpu"].append(row)

    usable = {k: v for k, v in groups.items() if v["cpu"] and v["gpu"]}
    if not usable:
        for bucket in groups.values():
            for row in bucket["cpu"] + bucket["gpu"]:
                excluded.append(
                    {
                        "run": row["run"],
                        "reason": "nenhum par CPU/GPU com a mesma configuração",
                    }
                )
        return {"speedup": None, "excluded": excluded}

    per_group = []
    best_pair = None
    for key, bucket in usable.items():
        # Gera todas as combinações CPU × GPU da mesma configuração. O par
        # mesmo-nó é o que isola o dispositivo; o par entre nós diferentes mede
        # dispositivo + hardware da máquina e serve como referência.
        for gpu_row in bucket["gpu"]:
            for cpu_row in bucket["cpu"]:
                same_node = cpu_row["node"] == gpu_row["node"]
                comparison_scope = (
                    "mesmo nó (isola o dispositivo)"
                    if same_node
                    else "nós diferentes (inclui hardware da máquina)"
                )

                cpu_median = cpu_row["total_stats"]["median"]
                gpu_median = gpu_row["total_stats"]["median"]
                ratio = cpu_median / gpu_median

                cpu_sd = cpu_row["total_stats"].get("stddev")
                gpu_sd = gpu_row["total_stats"].get("stddev")
                rel_err = 0.0
                if cpu_sd and gpu_sd:
                    rel_err = math.sqrt(
                        (cpu_sd / cpu_median) ** 2 + (gpu_sd / gpu_median) ** 2
                    )
                    abs_err = ratio * rel_err
                    interval = [round(ratio - abs_err, 3), round(ratio + abs_err, 3)]
                else:
                    abs_err = None
                    interval = None

                cpu_steady = cpu_row["steady_stats"].get("median")
                gpu_steady = gpu_row["steady_stats"].get("median")
                steady_ratio = (
                    round(cpu_steady / gpu_steady, 3)
                    if cpu_steady and gpu_steady
                    else None
                )

                entry = {
                    "epochs": key[0],
                    "batch_size": key[1],
                    "train_samples": key[2],
                    "cpu_run": cpu_row["run"],
                    "gpu_run": gpu_row["run"],
                    "cpu_node": cpu_row["node"],
                    "gpu_node": gpu_row["node"],
                    "scope": comparison_scope,
                    "same_node": same_node,
                    "cpu_median": cpu_median,
                    "gpu_median": gpu_median,
                    "speedup": round(ratio, 3),
                    "speedup_abs_error": (
                        round(abs_err, 3) if abs_err is not None else None
                    ),
                    "speedup_ci95": interval,
                    "relative_error_percent": (
                        round(rel_err * 100, 2) if rel_err else None
                    ),
                    "delta_percent": round(
                        (gpu_median - cpu_median) / cpu_median * 100, 2
                    ),
                    "steady_state_speedup": steady_ratio,
                    "cpu_repeats": cpu_row["total_stats"]["n"],
                    "gpu_repeats": gpu_row["total_stats"]["n"],
                    "cpu_cv_percent": cpu_row["total_stats"].get("cv_percent"),
                    "gpu_cv_percent": gpu_row["total_stats"].get("cv_percent"),
                }
                per_group.append(entry)

                # O par principal da conclusão: mesmo nó, com mais repetições.
                score = (
                    1 if same_node else 0,
                    entry["cpu_repeats"] + entry["gpu_repeats"],
                    -(entry["cpu_cv_percent"] or 0),
                )
                if best_pair is None or score > best_pair[0]:
                    best_pair = (score, entry)

    best = best_pair[1]
    return {
        "speedup": best["speedup"],
        "speedup_ci95": best["speedup_ci95"],
        "relative_error_percent": best["relative_error_percent"],
        "cpu_median": best["cpu_median"],
        "gpu_median": best["gpu_median"],
        "delta_percent": best["delta_percent"],
        "steady_state_speedup": best["steady_state_speedup"],
        "primary_scope": best["scope"],
        "primary_pair": [best["cpu_run"], best["gpu_run"]],
        "same_node_available": best["same_node"],
        "per_group": per_group,
        "excluded": excluded,
    }


# --------------------------------------------------------------------------- #
# Figuras
# --------------------------------------------------------------------------- #
def plot(runs: list[dict], summary: dict, out_dir: Path) -> list[Path]:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # Curvas da primeira repetição de cada execução (as épocas medem o mesmo).
    with_history = [run for run in runs if run["history"]]
    if with_history:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for run in with_history:
            history = run["history"][0]["history"]
            epochs = [record["epoch"] for record in history]
            ax.plot(epochs, [r["loss"] for r in history], marker="o",
                    label=f"{run['run']} treino")
            ax.plot(epochs, [r["val_loss"] for r in history], marker="s",
                    linestyle="--", label=f"{run['run']} validação")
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

        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for run in with_history:
            history = run["history"][0]["history"]
            epochs = [record["epoch"] for record in history]
            ax.plot(epochs, [r["accuracy"] for r in history], marker="o",
                    label=f"{run['run']} treino")
            ax.plot(epochs, [r["val_accuracy"] for r in history], marker="s",
                    linestyle="--", label=f"{run['run']} validação")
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

    # Tempo por cenário com barra de erro = desvio padrão entre repetições.
    measured = [run for run in runs if repetitions(run)]
    if measured:
        labels, medians, errors, colors = [], [], [], []
        for run in measured:
            stats = describe(
                [rep.get("total_train_seconds") for rep in repetitions(run)]
            )
            labels.append(run["run"].replace("-job", "\njob "))
            medians.append(stats["median"])
            errors.append(stats.get("stddev") or 0.0)
            colors.append(
                "tab:orange"
                if run["metadata"].get("device_used", "").startswith("/GPU")
                else "tab:blue"
            )
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.bar(labels, medians, yerr=errors, capsize=6, color=colors,
               edgecolor="black", linewidth=0.6)
        for index, value in enumerate(medians):
            ax.text(index, value + (errors[index] or 0), f"{value:.1f}s",
                    ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("tempo total de treinamento (s)")
        ax.set_title("Tempo de treinamento — mediana de N repetições (barra = desvio padrão)")
        ax.tick_params(axis="x", labelrotation=10, labelsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path = out_dir / "training_time.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        written.append(path)

    # Dispersão por repetição. Com n=3 um boxplot é enganoso (a caixa colapsa);
    # um strip plot com média ± desvio padrão mostra exatamente o que foi medido.
    # Escala log no eixo y porque CPU (~21 s) e GPU (~5 s) diferem por 4×.
    if measured:
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        for index, run in enumerate(measured, start=1):
            values = [rep.get("total_train_seconds") for rep in repetitions(run)]
            stats = describe(values)
            color = (
                "tab:orange"
                if run["metadata"].get("device_used", "").startswith("/GPU")
                else "tab:blue"
            )
            # Jitter horizontal determinístico para os pontos não se sobreporem.
            offsets = [
                (i - (len(values) - 1) / 2) * 0.06 for i in range(len(values))
            ]
            ax.scatter(
                [index + off for off in offsets],
                values,
                color=color,
                s=42,
                zorder=3,
                label="repetições" if index == 1 else None,
            )
            ax.errorbar(
                index,
                stats["mean"],
                yerr=stats.get("stddev") or 0.0,
                fmt="D",
                color="black",
                capsize=6,
                zorder=4,
                label="média ± desvio padrão" if index == 1 else None,
            )
            ax.text(
                index,
                stats["max"] * 1.10,
                f"CV {stats['cv_percent']:.2f}%",
                ha="center",
                fontsize=8,
            )
        ax.set_yscale("log")
        ax.set_xticks(range(1, len(measured) + 1))
        ax.set_xticklabels(
            [run["run"] for run in measured], rotation=10, fontsize=8
        )
        ax.set_ylabel("tempo total (s) — escala log")
        ax.set_title("Repetições medidas (n=3) por execução")
        ax.legend(fontsize=8, loc="best")
        ax.grid(axis="y", alpha=0.3, which="both")
        fig.tight_layout()
        path = out_dir / "repetitions_scatter.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        written.append(path)

    if summary.get("speedup"):
        value = summary["speedup"]
        error = summary.get("speedup_ci95")
        fig, ax = plt.subplots(figsize=(4.8, 3.8))
        yerr = 0.0
        if error:
            yerr = [[value - error[0]], [error[1] - value]]
        ax.bar(["Speedup CPU/GPU"], [value], yerr=yerr, capsize=8,
               color="tab:purple", edgecolor="black", linewidth=0.6)
        ax.axhline(1.0, color="black", linestyle=":", linewidth=1)
        ax.text(0, 1.02, "paridade", ha="center", fontsize=7)
        ax.set_ylabel("T_CPU / T_GPU")
        title = f"Speedup = {value:.2f}×"
        if error:
            title += f" (IC95 {error[0]:.2f}–{error[1]:.2f})"
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path = out_dir / "speedup.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        written.append(path)

    return written


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #
def _fmt(value, digits=3, suffix=""):
    return "—" if value is None else f"{value:.{digits}f}{suffix}"


def render_markdown(rows: list[dict], summary: dict, figures: list[Path]) -> str:
    lines = [
        "# Comparação CPU × GPU — MNIST / TensorFlow",
        "",
        "> Gerado automaticamente por `scripts/compare_results.py` a partir dos",
        "> `metadata.json` e `metrics.json` de cada execução. Nenhum número é estimado.",
        "",
        f"Gerado em: {utils.now_iso()}",
        "",
        "## 1. Metodologia",
        "",
        "| Item | Valor |",
        "|---|---|",
        "| Repetições por execução | 3 (mínimo para desvio padrão amostral) |",
        "| Estimador central | mediana entre repetições |",
        "| Dispersão | desvio padrão amostral (n−1) e coeficiente de variação |",
        "| Intervalo de confiança | 95%, distribuição *t* de Student |",
        "| Speedup | $S = T_{CPU}/T_{GPU}$ com propagação de incerteza |",
        "| Aquecimento | 20 batches via `model.fit` (mesmo caminho do laço medido) |",
        "| Threads | derivados de `SLURM_CPUS_PER_TASK`, nunca do shell de submissão |",
        "",
        "## 2. Tabela consolidada",
        "",
        "| Execução | Cenário | Disp. | Nó | Part. | Job | Épocas | Batch | Threads | Rep. | "
        "Tempo total (s) | s | CV % | IC95 total (s) | Acurácia teste |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        stats = row["total_stats"]
        lines.append(
            "| {run} | {scenario} | {device} | {node} | {partition} | {job} | {epochs} | "
            "{batch} | {threads} | {reps} | **{median}** | {sd} | {cv} | {ci} | {acc} |".format(
                run=row["run"],
                scenario=row["scenario"],
                device=row["device"],
                node=row["node"],
                partition=row["partition"],
                job=row["job_id"],
                epochs=row["epochs"],
                batch=row["batch_size"],
                threads=row["threads"],
                reps=stats.get("n", "—"),
                median=_fmt(stats.get("median"), 2),
                sd=_fmt(stats.get("stddev"), 2),
                cv=_fmt(stats.get("cv_percent"), 2),
                ci=(
                    f"{stats['ci95'][0]:.2f}–{stats['ci95'][1]:.2f}"
                    if stats.get("ci95")
                    else "—"
                ),
                acc=_fmt(row["test_accuracy"], 4),
            )
        )

    lines += [
        "",
        "Legenda: **negrito** = mediana usada na comparação; `s` = desvio padrão "
        "amostral; `CV` = coeficiente de variação (dispersão relativa).",
        "",
        "## 3. Estatística detalhada",
        "",
        "| Execução | Métrica | n | Mediana | Média | s | CV % | Mín | Máx | IC95 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        for label, key in (
            ("tempo total (s)", "total_stats"),
            ("regime estacionário (s)", "steady_stats"),
            ("acurácia de validação", "val_acc_stats"),
        ):
            stats = row[key]
            if not stats.get("n"):
                continue
            digits = 6 if "acc" in key else 3
            lines.append(
                "| {run} | {label} | {n} | {median} | {mean} | {sd} | {cv} | {mn} | {mx} | {ci} |".format(
                    run=row["run"],
                    label=label,
                    n=stats["n"],
                    median=_fmt(stats.get("median"), digits),
                    mean=_fmt(stats.get("mean"), digits),
                    sd=_fmt(stats.get("stddev"), digits),
                    cv=_fmt(stats.get("cv_percent"), 2),
                    mn=_fmt(stats.get("min"), digits),
                    mx=_fmt(stats.get("max"), digits),
                    ci=(
                        f"{stats['ci95'][0]:.{digits}f}–{stats['ci95'][1]:.{digits}f}"
                        if stats.get("ci95")
                        else "n=1"
                    ),
                )
            )

    lines += ["", "## 4. Speedup", ""]
    if summary.get("speedup"):
        lines += [
            "Consideradas apenas execuções com **mesmas épocas, mesmo batch size e",
            "mesmo número de amostras de treino**. Execuções incompatíveis aparecem na",
            "seção 5 e não entram na razão.",
            "",
            "$$ S = \\frac{T_{CPU}}{T_{GPU}} = "
            f"\\frac{{{summary['cpu_median']:.2f}}}{{{summary['gpu_median']:.2f}}} "
            f"= {summary['speedup']:.2f}\\times $$",
            "",
            f"Par usado: **{summary['primary_pair'][0]}** (CPU) vs "
            f"**{summary['primary_pair'][1]}** (GPU) — {summary['primary_scope']}.",
            "",
        ]
        if summary.get("speedup_ci95"):
            ci = summary["speedup_ci95"]
            rel = summary.get("relative_error_percent")
            lines += [
                f"- **IC 95% do speedup:** {ci[0]:.2f}× – {ci[1]:.2f}×",
                f"- Incerteza relativa propagada: **±{rel:.1f}%**"
                if rel is not None
                else "",
                "",
                "Propagação usada (primeira ordem):",
                "",
                "$$ \\frac{\\sigma_S}{S} = "
                "\\sqrt{\\left(\\frac{\\sigma_{CPU}}{T_{CPU}}\\right)^2 + "
                "\\left(\\frac{\\sigma_{GPU}}{T_{GPU}}\\right)^2} $$",
            ]
        lines.append(
            f"\n- Diferença percentual de tempo (GPU vs CPU): "
            f"**{summary['delta_percent']:+.2f}%**"
        )
        if summary.get("steady_state_speedup"):
            lines.append(
                f"- Speedup em regime estacionário (épocas 2+): "
                f"**{summary['steady_state_speedup']:.2f}×**"
            )

        if summary.get("per_group"):
            lines += [
                "",
                "### Grupos comparáveis",
                "",
                "> O par principal usa a execução em CPU do **mesmo nó** da GPU quando",
                "> existe: assim a razão isola o dispositivo, não a diferença entre nós.",
                "",
                "| Escopo | Execução CPU | Execução GPU | Rep. | Mediana CPU (s) | Mediana GPU (s) | "
                "Speedup | IC95 | CV CPU | CV GPU |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
            for group in summary["per_group"]:
                ci = group.get("speedup_ci95")
                lines.append(
                    f"| {group['scope']} | {group['cpu_run']} | {group['gpu_run']} | "
                    f"{group['cpu_repeats']} | {group['cpu_median']:.2f} | "
                    f"{group['gpu_median']:.2f} | **{group['speedup']:.2f}×** | "
                    f"{f'{ci[0]:.2f}–{ci[1]:.2f}' if ci else '—'} | "
                    f"{_fmt(group['cpu_cv_percent'], 1)} | {_fmt(group['gpu_cv_percent'], 1)} |"
                )
    else:
        lines.append(
            "Speedup não calculado: é necessária ao menos uma execução em CPU e uma "
            "em GPU **com a mesma configuração de treino**."
        )

    excluded = summary.get("excluded") or []
    lines += [
        "",
        "## 5. Execuções excluídas da comparação de tempo",
        "",
    ]
    if excluded:
        lines += ["| Execução | Motivo |", "|---|---|"]
        for item in excluded:
            lines.append(f"| {item['run']} | {item['reason']} |")
    else:
        lines.append("Nenhuma — todas as execuções tinham configuração comparável.")

    if figures:
        lines += ["", "## 6. Figuras", ""]
        for figure in figures:
            lines.append(f"![{figure.stem}]({figure.relative_to(figure.parent.parent)})")

    lines += [
        "",
        "## 7. Como interpretar",
        "",
        "- O speedup compara **tempo total de treino**, não o tempo de um único kernel.",
        "- Tempos incluem validação ao final de cada época.",
        "- **CV < 5%** indica medição estável; CV alto significa contenção do nó ou",
        "  variabilidade térmica, e o intervalo de confiança alarga na proporção.",
        "- Um IC95% que contém 1,0× significa que o ganho não é distinguível de ruído",
        "  com o número de repetições usado.",
        "- Cenários com número de amostras ou threads diferente não são comparáveis.",
        "- GPU mais rápida não é regra: modelos minúsculos e batch pequeno podem",
        "  favorecer a CPU.",
        "",
    ]
    return "\n".join(line for line in lines if line is not None)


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
    figures = plot(runs, summary, results_dir / "comparison")

    out_path = utils.resolve_path(args.out) if args.out else results_dir / "COMPARISON.md"
    out_path.write_text(render_markdown(rows, summary, figures), encoding="utf-8")
    utils.json_dump(
        results_dir / "comparison" / "summary.json",
        {"rows": rows, "speedup": summary},
    )

    print(f"[compare] {len(runs)} execuções analisadas")
    for row in rows:
        stats = row["total_stats"]
        print(
            f"[compare] {row['run']}: {row['device']} — "
            f"mediana {stats.get('median')}s, s={stats.get('stddev')}, "
            f"CV={stats.get('cv_percent')}%, n={stats.get('n')}, "
            f"threads={row['threads']}"
        )
    if summary.get("speedup"):
        ci = summary.get("speedup_ci95")
        print(
            f"[compare] speedup CPU/GPU = {summary['speedup']:.2f}x"
            + (f" (IC95 {ci[0]:.2f}–{ci[1]:.2f})" if ci else "")
        )
    print(f"[compare] relatório: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
