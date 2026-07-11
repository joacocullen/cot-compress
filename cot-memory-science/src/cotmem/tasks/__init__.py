"""Construcción de tareas multiturno con dependencia de razonamiento controlada.

- sharding.py    : parte problemas de razonamiento en turnos (estilo Laban 2025).
- dependency.py  : gradúa y *verifica* la dependencia entre turnos (manipulation
                   check de la v2): si borramos/desordenamos el razonamiento
                   previo y el desempeño NO cae, la tarea no está en el régimen.
"""

from .sharding import (
    MultiTurnTask,
    Turn,
    extract_labeled_values,
    reference_from_labeled_trace,
    shard_task,
)
from .dependency import DependencyLevel, manipulation_check

__all__ = [
    "shard_task",
    "MultiTurnTask",
    "Turn",
    "extract_labeled_values",
    "reference_from_labeled_trace",
    "DependencyLevel",
    "manipulation_check",
]
