"""Testes do resumo estatístico e da resolução de threads.

Não dependem de TensorFlow nem de dados: cobrem a lógica que decide os números
publicados no relatório comparativo.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import compare_results  # noqa: E402
import utils  # noqa: E402


# --------------------------------------------------------------------------- #
# describe()
# --------------------------------------------------------------------------- #
def test_describe_amostra_conhecida() -> None:
    """Confere contra cálculo manual com 3 valores."""
    stats = compare_results.describe([10.0, 12.0, 14.0])

    assert stats["n"] == 3
    assert stats["mean"] == pytest.approx(12.0)
    assert stats["median"] == pytest.approx(12.0)
    # s = sqrt(((−2)² + 0² + 2²) / 2) = sqrt(4) = 2
    assert stats["stddev"] == pytest.approx(2.0)
    # CV = 2 / 12 * 100
    assert stats["cv_percent"] == pytest.approx(16.67, abs=0.01)
    # IC95: t(2) = 4.303 → 4.303 * 2 / sqrt(3)
    assert stats["ci95_halfwidth"] == pytest.approx(4.303 * 2 / math.sqrt(3), abs=1e-3)


def test_describe_n_um_nao_inventa_dispersao() -> None:
    """Com n=1, desvio padrão não é estimável: deve ser None, nunca 0."""
    stats = compare_results.describe([42.0])

    assert stats["n"] == 1
    assert stats["mean"] == pytest.approx(42.0)
    assert stats["stddev"] is None
    assert stats["cv_percent"] is None
    assert stats["ci95_halfwidth"] is None


def test_describe_amostra_vazia() -> None:
    stats = compare_results.describe([])
    assert stats["n"] == 0


def test_describe_valores_repetidos_tem_sd_zero() -> None:
    stats = compare_results.describe([5.0, 5.0, 5.0])
    assert stats["stddev"] == pytest.approx(0.0)
    assert stats["cv_percent"] == pytest.approx(0.0)


def test_describe_ignora_none() -> None:
    stats = compare_results.describe([10.0, None, 12.0])
    assert stats["n"] == 2


def test_t_critical_cobre_graus_de_liberdade_usados() -> None:
    """n=3 → df=2; a tabela precisa ter essa entrada."""
    assert 2 in compare_results.T_CRITICAL_95
    assert compare_results.T_CRITICAL_95[2] == pytest.approx(4.303)


# --------------------------------------------------------------------------- #
# resolve_threads()
# --------------------------------------------------------------------------- #
def test_threads_explicito_vence_tudo(monkeypatch) -> None:
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    assert utils.resolve_threads(4, {"threads": 2}) == (4, "--threads")


def test_threads_do_slurm_vence_ambiente_herdado(monkeypatch) -> None:
    """O bug que invalidou as medições anteriores: OMP=64 em alocação de 8."""
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    assert utils.resolve_threads(None, {}) == (8, "SLURM_CPUS_PER_TASK")


def test_threads_da_config_quando_nao_ha_slurm(monkeypatch) -> None:
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert utils.resolve_threads(None, {"threads": 6}) == (6, "config")


def test_threads_fallback_nproc(monkeypatch) -> None:
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    count, source = utils.resolve_threads(None, {})
    assert count >= 1
    assert source == "nproc"


def test_threads_slurm_invalido_e_ignorado(monkeypatch) -> None:
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "abc")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    count, source = utils.resolve_threads(None, {})
    assert source == "nproc"
    assert count >= 1


# --------------------------------------------------------------------------- #
# Speedup: propagação de incerteza
# --------------------------------------------------------------------------- #
def test_propagacao_de_incerteza_do_speedup() -> None:
    """σ_S/S = sqrt((σc/Tc)² + (σg/Tg)²) — conferido à mão."""
    cpu_median, gpu_median = 20.0, 10.0
    cpu_sd, gpu_sd = 1.0, 0.5

    rows = [
        {
            "run": "cpu-run",
            "device": "/CPU:0",
            "node": "node-cpu",
            "epochs": 5,
            "batch_size": 128,
            "train_samples": 50000,
            "limit_train": None,
            "total_stats": {
                "n": 3,
                "median": cpu_median,
                "stddev": cpu_sd,
                "cv_percent": 5.0,
            },
            "steady_stats": {"median": 16.0},
        },
        {
            "run": "gpu-run",
            "device": "/GPU:0",
            "node": "node-gpu",
            "epochs": 5,
            "batch_size": 128,
            "train_samples": 50000,
            "limit_train": None,
            "total_stats": {
                "n": 3,
                "median": gpu_median,
                "stddev": gpu_sd,
                "cv_percent": 5.0,
            },
            "steady_stats": {"median": 4.0},
        },
    ]

    summary = compare_results.speedups(rows)

    assert summary["speedup"] == pytest.approx(2.0)
    expected_rel = math.sqrt((cpu_sd / cpu_median) ** 2 + (gpu_sd / gpu_median) ** 2)
    assert summary["relative_error_percent"] == pytest.approx(expected_rel * 100, abs=0.01)
    expected_abs = 2.0 * expected_rel
    assert summary["speedup_ci95"][0] == pytest.approx(2.0 - expected_abs, abs=1e-3)
    assert summary["speedup_ci95"][1] == pytest.approx(2.0 + expected_abs, abs=1e-3)
    assert summary["steady_state_speedup"] == pytest.approx(4.0)


def test_speedup_nao_compara_configuracoes_diferentes() -> None:
    """Batch diferente → nenhum grupo utilizável; speedup deve ser None."""
    rows = [
        {
            "run": "cpu-run",
            "device": "/CPU:0",
            "node": "node-cpu",
            "epochs": 5,
            "batch_size": 128,
            "train_samples": 50000,
            "limit_train": None,
            "total_stats": {"n": 3, "median": 20.0, "stddev": 1.0},
            "steady_stats": {},
        },
        {
            "run": "gpu-run",
            "device": "/GPU:0",
            "node": "node-gpu",
            "epochs": 5,
            "batch_size": 256,
            "train_samples": 50000,
            "limit_train": None,
            "total_stats": {"n": 3, "median": 10.0, "stddev": 0.5},
            "steady_stats": {},
        },
    ]

    summary = compare_results.speedups(rows)
    assert summary["speedup"] is None
    assert {item["run"] for item in summary["excluded"]} == {"cpu-run", "gpu-run"}


def test_smoke_test_excluido_da_comparacao() -> None:
    rows = [
        {
            "run": "smoke",
            "device": "/CPU:0",
            "node": "login",
            "epochs": 1,
            "batch_size": 128,
            "train_samples": 2000,
            "limit_train": 2000,
            "total_stats": {"n": 1, "median": 0.9, "stddev": None},
            "steady_stats": {},
        },
        {
            "run": "cpu-run",
            "device": "/CPU:0",
            "node": "node-cpu",
            "epochs": 5,
            "batch_size": 128,
            "train_samples": 50000,
            "limit_train": None,
            "total_stats": {"n": 3, "median": 20.0, "stddev": 1.0},
            "steady_stats": {},
        },
        {
            "run": "gpu-run",
            "device": "/GPU:0",
            "node": "node-gpu",
            "epochs": 5,
            "batch_size": 128,
            "train_samples": 50000,
            "limit_train": None,
            "total_stats": {"n": 3, "median": 10.0, "stddev": 0.5},
            "steady_stats": {},
        },
    ]

    summary = compare_results.speedups(rows)

    assert summary["speedup"] == pytest.approx(2.0)
    assert summary["excluded"][0]["run"] == "smoke"
