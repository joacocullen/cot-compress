"""Métricas del paper sobre conjuntos de `RunResult`.

Trabajan sobre listas de `RunResult` (ver runner.multiturn). Convenciones:
  - "éxito" de una conversación = corrección del ÚLTIMO turno (respuesta final).
  - utilidad futura = corrección en turnos N+k que dependen del razonamiento previo.
  - costo amortizado = tokens de contexto acumulados vs. desempeño.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np


def _as_float(b: Optional[bool]) -> float:
    return 1.0 if b else 0.0


def final_correct(result) -> float:
    """Corrección del último turno con referencia (éxito de la conversación)."""
    graded = [log for log in result.logs if log.correct is not None]
    return _as_float(graded[-1].correct) if graded else 0.0


def performance(run_results) -> float:
    """Tasa de éxito agregada (media de corrección del turno final)."""
    if not run_results:
        return float("nan")
    return float(np.mean([final_correct(r) for r in run_results]))


def graded_turn_accuracy(run_results, *, dependent_only: bool = False) -> float:
    """Accuracy sobre todos los turnos calificables, con filtro opcional."""
    vals = []
    for result in run_results:
        for log in result.logs:
            if log.correct is None or (dependent_only and not log.depends_on_prev):
                continue
            vals.append(_as_float(log.correct))
    return float(np.mean(vals)) if vals else float("nan")


def compression_ratio(run_results) -> float:
    """Tokens persistidos sobre tokens de CoT crudo; 0 para descarte."""
    raw = 0
    memory = 0
    for result in run_results:
        for log in result.logs:
            raw += getattr(log, "raw_cot_tokens", 0)
            memory += getattr(log, "memory_tokens", 0)
    return float(memory / raw) if raw else float("nan")


def future_utility(run_results, *, k: int = 1) -> float:
    """Desempeño en turnos N+k que dependen del razonamiento previo.

    Aísla el efecto de la representación c(·) sobre turnos POSTERIORES (los que
    reutilizan el razonamiento), no sobre el turno donde se generó.
    """
    vals = []
    for result in run_results:
        for log in result.logs:
            if log.turn_idx >= k and log.depends_on_prev and log.correct is not None:
                vals.append(_as_float(log.correct))
    return float(np.mean(vals)) if vals else float("nan")


def conversation_tokens(result) -> int:
    """Costo total: prompts, completions y llamadas del compresor."""
    return int(sum(
        log.prompt_tokens
        + log.completion_tokens
        + getattr(log, "compression_input_tokens", 0)
        + getattr(log, "compression_output_tokens", 0)
        for log in result.logs
    ))


def amortized_cost(run_results) -> List[Tuple[float, float]]:
    """Puntos (tokens_de_contexto, desempeño) por corrida, para el frente de Pareto."""
    return [(float(conversation_tokens(r)), final_correct(r)) for r in run_results]


def pareto_point(run_results) -> Tuple[float, float]:
    """Resume un conjunto (p.ej. una condición) en (tokens_medios, desempeño_medio)."""
    pts = amortized_cost(run_results)
    if not pts:
        return (float("nan"), float("nan"))
    toks, perf = zip(*pts)
    return (float(np.mean(toks)), float(np.mean(perf)))


def ranking_inversion(intra_turn_rank: Sequence[str], future_rank: Sequence[str]) -> float:
    """Correlación de rangos (Spearman) entre fidelidad intra-turno y utilidad futura.

    Valor cercano a -1 = inversión fuerte (H2): lo que es mejor intra-turno es peor
    a futuro. Ambas secuencias son nombres de estrategia ordenados por cada criterio.
    """
    common = [s for s in intra_turn_rank if s in future_rank]
    if len(common) < 2:
        return float("nan")
    pos_a = {s: i for i, s in enumerate(intra_turn_rank)}
    pos_b = {s: i for i, s in enumerate(future_rank)}
    a = np.array([pos_a[s] for s in common], dtype=float)
    b = np.array([pos_b[s] for s in common], dtype=float)
    try:
        from scipy.stats import spearmanr

        rho = spearmanr(a, b).correlation
        return float(rho) if rho == rho else float("nan")  # nan-safe
    except Exception:
        # Pearson sobre los rangos como fallback sin scipy.
        if a.std() == 0 or b.std() == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])


def bootstrap_ci(values: Sequence[float], *, alpha: float = 0.05, n: int = 10000):
    """Intervalo de confianza por bootstrap percentil de la media. Devuelve (lo, hi)."""
    arr = np.asarray([v for v in values if v == v], dtype=float)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(0)
    means = arr[rng.integers(0, arr.size, size=(n, arr.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def clustered_performance_ci(run_results):
    """Bootstrap por tarea, manteniendo juntos niveles y seeds de cada problema."""
    by_task = {}
    for result in run_results:
        by_task.setdefault(result.task_id, []).append(final_correct(result))
    task_means = [float(np.mean(values)) for values in by_task.values()]
    return bootstrap_ci(task_means)


def paired_performance_delta(runs_a, runs_b):
    """Diferencia pareada A-B usando tarea, seed y hash de traza como unidad."""
    def keyed(runs):
        return {
            (
                r.task_id,
                r.meta.get("dependency_level"),
                r.meta.get("seed"),
                r.meta.get("trace_hash"),
            ): final_correct(r)
            for r in runs
        }

    a, b = keyed(runs_a), keyed(runs_b)
    keys = sorted(set(a) & set(b))
    diffs = {k: a[k] - b[k] for k in keys}
    by_task = {}
    for key, diff in diffs.items():
        by_task.setdefault(key[0], []).append(diff)
    task_diffs = [float(np.mean(values)) for values in by_task.values()]
    mean = float(np.mean(task_diffs)) if task_diffs else float("nan")
    lo, hi = bootstrap_ci(task_diffs) if task_diffs else (float("nan"), float("nan"))
    return mean, (lo, hi), len(keys), len(task_diffs)
