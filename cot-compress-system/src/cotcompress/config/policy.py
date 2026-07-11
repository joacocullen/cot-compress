"""Política de compresión. El default sale de la mejor condición del paper."""

from __future__ import annotations

from dataclasses import dataclass

from ..compression.base import CompressionSource


@dataclass
class Policy:
    strategy: str = "structured"          # default provisorio; lo fija la ciencia
    source: CompressionSource = CompressionSource.SELF
    token_budget: int = 512               # presupuesto para c(CoT)
    max_turns_in_memory: int = 8          # evicción
    fallback_strategy: str = "answer_only"  # si la compresión falla


# El loop ciencia<->ingeniería: cuando los experimentos identifiquen la
# representación que domina el frente costo-desempeño, se pega acá como default.
DEFAULT_POLICY = Policy()
