"""Contrato del núcleo de compresión: tipos, ABC y registro de estrategias.

Este archivo define el *seam* compartido entre el proxy y los experimentos.
Mantenerlo estable: cambios acá rompen ambos lados.
"""

from __future__ import annotations

import enum
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional


class CompressionSource(enum.Enum):
    """Quién genera la compresión. Ortogonal a la estrategia."""

    SELF = "self"          # el mismo modelo resume su razonamiento
    EXTERNAL = "external"  # un modelo auxiliar comprime
    RULE = "rule"          # compresión no-LLM (truncado/reglas)  [v2]


@dataclass
class TurnReasoning:
    """Salida de un turno antes de comprimir."""

    cot: str                       # razonamiento crudo (CoT_N)
    answer: str                    # respuesta final a_N (SIEMPRE se conserva)
    raw_tokens: Optional[int] = None
    meta: Dict = field(default_factory=dict)


@dataclass
class CompressionResult:
    """Representación comprimida que se reinyecta en el turno N+1."""

    text: str                      # c(CoT_N) que va al contexto
    strategy: str                  # nombre de la estrategia usada
    source: CompressionSource
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    latency_ms: Optional[float] = None
    ok: bool = True                # False si hubo fallback (ver robustez)
    fallback_reason: Optional[str] = None
    meta: Dict = field(default_factory=dict)


class CompressionStrategy(ABC):
    """Una elección de c(·). Implementar `compress`.

    `llm_call` es una función opcional (prompt -> str) inyectada por el caller.
    Las estrategias no-LLM (truncado/reglas) la ignoran; eso es justamente lo
    que permite separar "menos texto" de "texto reescrito" (confound
    filtrado vs. regeneración, v2).
    """

    name: str = "base"

    @abstractmethod
    def compress(
        self,
        turn: TurnReasoning,
        *,
        source: CompressionSource = CompressionSource.SELF,
        llm_call: Optional[Callable[[str], str]] = None,
    ) -> CompressionResult:
        raise NotImplementedError


# --- Registro de estrategias -------------------------------------------------

REGISTRY: Dict[str, CompressionStrategy] = {}


def register(strategy):
    """Registra una estrategia. Acepta una instancia o una clase (decorador).

    Usado como decorador de clase: instancia la clase y guarda la instancia,
    devolviendo la clase original intacta.
    """
    if isinstance(strategy, type):
        REGISTRY[strategy.name] = strategy()
        return strategy
    REGISTRY[strategy.name] = strategy
    return strategy


def get_strategy(name: str) -> CompressionStrategy:
    if name not in REGISTRY:
        raise KeyError(
            f"Estrategia desconocida: {name!r}. Disponibles: {sorted(REGISTRY)}"
        )
    return REGISTRY[name]
