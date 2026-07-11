"""Métricas del paper.

(1) Desempeño primario por benchmark (éxito / corrección del estado final).
(2) Utilidad futura: desempeño en el turno N+k en función de la representación
    elegida en N (todo lo demás fijo) + métrica de INVERSIÓN de ranking respecto
    de la fidelidad intra-turno.
(3) Costo amortizado: desempeño vs. tokens de contexto (frente de Pareto).
Con varios rollouts/seeds por celda e intervalos de confianza (v2).
"""

from .metrics import (
    performance,
    future_utility,
    amortized_cost,
    ranking_inversion,
    bootstrap_ci,
    clustered_performance_ci,
    compression_ratio,
    graded_turn_accuracy,
    paired_performance_delta,
)

__all__ = [
    "performance",
    "future_utility",
    "amortized_cost",
    "ranking_inversion",
    "bootstrap_ci",
    "clustered_performance_ci",
    "compression_ratio",
    "graded_turn_accuracy",
    "paired_performance_delta",
]
