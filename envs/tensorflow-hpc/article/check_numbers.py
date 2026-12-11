#!/usr/bin/env python3
"""Verifica que os números citados no artigo conferem com os artefatos medidos.

Este script existe porque um artigo é texto livre: é possível (e já aconteceu em
outros projetos) editar um número no corpo do texto e esquecer de atualizar a
tabela. Aqui cada valor publicado é comparado com a fonte primária
(`results/comparison/summary.json` e `results/*/metrics.json`).

Uso:
    python article/check_numbers.py

Código de retorno 0 quando todos os valores conferem; 1 caso contrário.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ARTICLE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ARTICLE_DIR.parent
RESULTS = PROJECT_ROOT / "results"

# Decimais no texto usam vírgula (padrão brasileiro); os JSONs usam ponto.
def br(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def load(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def article_text() -> str:
    parts = [(ARTICLE_DIR / "main.tex").read_text(encoding="utf-8")]
    for section in sorted((ARTICLE_DIR / "sections").glob("*.tex")):
        parts.append(section.read_text(encoding="utf-8"))
    raw = "\n".join(parts)
    # Normaliza as construções tipográficas do LaTeX para que a comparação
    # textual encontre o número como ele é exibido no PDF.
    raw = raw.replace("{,}", ",")     # 4{,}12 -> 4,12
    raw = raw.replace("\\,", "")      # 225\,034 -> 225034
    raw = raw.replace("\\%", "%")     # 75{,}76\% -> 75,76%
    raw = raw.replace("~", " ")       # espaço inquebrável
    raw = raw.replace("\\ ", " ")
    return raw


def main() -> int:
    summary = load(RESULTS / "comparison" / "summary.json")
    speedup = summary["speedup"]
    rows = {row["run"]: row for row in summary["rows"]}
    text = article_text()

    # Mapeia execução -> cenário do artigo, conforme documentado em results/README.
    cenario = {
        "cpuA-job27272": "A",
        "b-job27274": "B",
        "c-job27273": "C",
    }

    checks: list[tuple[str, str, bool]] = []

    def expect(description: str, needle: str) -> None:
        checks.append((description, needle, needle in text))

    # --- Tempos medianos ---------------------------------------------------
    for run, letra in cenario.items():
        mediana = rows[run]["total_stats"]["median"]
        expect(f"mediana do cenário {letra}", br(mediana))
        desvio = rows[run]["total_stats"]["stddev"]
        expect(f"desvio padrão do cenário {letra}", br(desvio))
        cv = rows[run]["total_stats"]["cv_percent"]
        expect(f"CV do cenário {letra}", br(cv, 2))

    # --- Speedup -----------------------------------------------------------
    expect("speedup principal", br(speedup["speedup"], 2))
    expect("limite inferior do IC", br(speedup["speedup_ci95"][0], 2))
    expect("limite superior do IC", br(speedup["speedup_ci95"][1], 2))
    expect("incerteza relativa", br(speedup["relative_error_percent"], 1))
    expect("redução percentual", br(abs(speedup["delta_percent"]), 2))
    # O speedup de regime estacionário também é reportado no texto.
    expect("speedup em regime estacionário", br(speedup["steady_state_speedup"], 2))

    # --- Acurácias de teste ------------------------------------------------
    for run, letra in cenario.items():
        metrics = load(RESULTS / run / "metrics.json")
        expect(f"acurácia de teste do cenário {letra}", br(metrics["accuracy"], 4))
        expect(f"erros do cenário {letra}", str(metrics["errors"]))

    # --- Modelo ------------------------------------------------------------
    metadata = load(RESULTS / "c-job27273" / "metadata.json")
    parametros = metadata["model"]["parameters"]
    expect("parâmetros treináveis", str(parametros))

    # --- GPU ---------------------------------------------------------------
    gpu = load(RESULTS / "c-job27273" / "check_gpu.json")
    uso = gpu["gpu_usage_during_train"]
    expect("utilização máxima da GPU", str(int(uso["max_utilization_percent"])))
    # O artigo descreve as duas evidências de uso efetivo em vez de citar "PASS".
    expect("memória observada na GPU", str(int(uso["max_memory_used_mb"])))

    # --- Regime estacionário ----------------------------------------------
    for run, letra in cenario.items():
        steady = rows[run]["steady_stats"]["median"]
        expect(f"regime estacionário do cenário {letra}", br(steady))

    # --- Relatório ---------------------------------------------------------
    falhas = [item for item in checks if not item[2]]
    for description, needle, ok in checks:
        status = "ok " if ok else "FALTA"
        print(f"[{status}] {description}: {needle!r}")

    print()
    if falhas:
        print(f"REPROVADO: {len(falhas)} de {len(checks)} valores não conferem.")
        return 1
    print(f"APROVADO: {len(checks)} valores do artigo conferem com os artefatos.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
