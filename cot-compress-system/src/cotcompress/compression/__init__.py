"""Estrategias de compresión del razonamiento entre turnos.

NÚCLEO COMPARTIDO (canónico). Este módulo es la implementación de referencia de
la función ``c(·)`` del paper. Tanto el sistema (proxy CoT-Compress) como la
parte científica (cot-memory-science) consumen estas estrategias, de modo que
"la política óptima de los experimentos se vuelve el default del proxy".

Cada estrategia mapea un razonamiento crudo (CoT_N) a una representación
comprimida que se reinyecta en el contexto del turno N+1. Las condiciones
corresponden 1:1 con las del paper (preentrega-acl.tex, Sección 1):

    CoT total -> estructurado -> resumen -> caveman -> solo respuesta

Las fuentes de compresión (quién genera la compresión) son ortogonales a la
estrategia y se modelan aparte (ver ``CompressionSource``):
    - self      : autocompresión (el mismo modelo resume su razonamiento)
    - external  : un modelo auxiliar comprime
    - rule      : compresión NO-LLM (truncado / extracción por reglas)  [v2]
"""

from .base import (
    CompressionResult,
    CompressionSource,
    CompressionStrategy,
    REGISTRY,
    get_strategy,
    register,
)

# Importar las estrategias puebla el REGISTRY vía sus decoradores @register.
from . import strategies  # noqa: E402,F401

__all__ = [
    "CompressionResult",
    "CompressionSource",
    "CompressionStrategy",
    "REGISTRY",
    "get_strategy",
    "register",
]
