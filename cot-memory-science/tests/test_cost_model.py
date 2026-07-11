"""Tests de ``cost_model`` (la frontera de costo preserve/discard).

Portado de la rama ``feat/preserve-thinking-tau2-eval`` (Juan Wisznia),
``preserve-thinking-eval/theory/test_cost_model.py``, adaptado a
``math.isclose`` (sin ``pytest.approx``) para no depender de nada mas que
stdlib + pytest-runner. Cubre el limite denso idealizado, el escalado
hibrido ``1/f``, los valores de K verificados del registry, la frontera de
decision y las precondiciones.
"""

from __future__ import annotations

import math

import pytest

from cotmem.analysis.cost_model import (
    REGISTRY,
    ModelSpec,
    breakeven_reasoning,
    decide,
    delta_cost,
    spec_qwen36_35b_a3b,
)


def test_dense_ideal_k_reduces_to_12_dmodel() -> None:
    # Si N_active = 12 * L * d^2 y f = 1, K colapsa al idealizado 12 * d_model.
    d, layers = 2048, 28
    n = 12 * layers * d * d
    spec = ModelSpec("ideal", n, layers, d, 1.0, "dense")
    assert math.isclose(spec.crossover_k, 12 * d)


def test_hybrid_multiplies_k_by_inverse_f() -> None:
    dense = ModelSpec("d", 3_000_000_000, 40, 2048, 1.0, "dense")
    hybrid = ModelSpec("h", 3_000_000_000, 40, 2048, 0.25, "hybrid")
    assert math.isclose(hybrid.crossover_k, dense.crossover_k / 0.25)


def test_verified_registry_k_values() -> None:
    assert math.isclose(REGISTRY["qwen3-1.7b"].crossover_k, 29_645, rel_tol=1e-3)
    assert math.isclose(REGISTRY["qwen3-next-80b-a3b"].crossover_k, 122_070, rel_tol=1e-3)
    assert math.isclose(REGISTRY["qwen35-36-35b-a3b"].crossover_k, 146_484, rel_tol=1e-3)


def test_hybrid_3b_preserves_longer_than_dense_70b() -> None:
    # Punchline del paper: un hibrido con 3B activos preserva razonamiento
    # durante mas turnos que un denso de 70B.
    assert REGISTRY["qwen35-36-35b-a3b"].crossover_k > REGISTRY["llama-70b"].crossover_k


def test_decision_boundary_matches_delta_sign() -> None:
    spec = REGISTRY["qwen3-1.7b"]
    sum_a = 2_000.0
    r_star = breakeven_reasoning(spec, sum_a)
    assert decide(spec, r_star * 0.9, sum_a) == "preserve"
    assert decide(spec, r_star * 1.1, sum_a) == "discard"
    assert math.isclose(delta_cost(spec, r_star, sum_a), 0.0, abs_tol=1e-3)


def test_breakeven_is_sqrt_k_sum_a() -> None:
    spec = REGISTRY["deepseek-v3"]
    assert math.isclose(
        breakeven_reasoning(spec, 1_000.0),
        math.sqrt(spec.crossover_k * 1_000.0),
    )


def test_no_reasoning_always_preserves() -> None:
    # sum_r = 0 -> nada que cargar -> preserve es estrictamente mas barato para sum_a > 0.
    spec = REGISTRY["qwen-7b"]
    assert decide(spec, 0.0, 500.0) == "preserve"
    assert delta_cost(spec, 0.0, 500.0) > 0


@pytest.mark.parametrize(
    "override",
    [
        {"n_active_params": 0},
        {"n_layers": 0},
        {"d_model": -1},
        {"attn_fraction": 0.0},
        {"attn_fraction": 1.5},
    ],
)
def test_invalid_specs_raise(override: dict) -> None:
    base = {"name": "x", "n_active_params": 10, "n_layers": 2, "d_model": 8}
    base.update(override)
    with pytest.raises(ValueError):
        ModelSpec(**base)  # type: ignore[arg-type]


def test_negative_token_counts_raise() -> None:
    spec = REGISTRY["qwen-7b"]
    with pytest.raises(ValueError):
        delta_cost(spec, -1.0, 100.0)
    with pytest.raises(ValueError):
        breakeven_reasoning(spec, -1.0)


def test_spec_qwen36_35b_a3b_matches_registry() -> None:
    spec = spec_qwen36_35b_a3b()
    assert spec is REGISTRY["qwen35-36-35b-a3b"]
    assert spec.n_layers == 40
    assert spec.d_model == 2048
    assert math.isclose(spec.attn_fraction, 0.25)
    assert math.isclose(spec.crossover_k, 146_484.375, rel_tol=1e-6)
