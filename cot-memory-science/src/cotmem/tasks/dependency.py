"""Graduación y verificación de la dependencia entre turnos.

Implementa el *manipulation check* (v2): la dependencia es una aserción hasta
que se la mide. Si borramos o desordenamos el razonamiento previo y el desempeño
NO cae, esa tarea no está en nuestro régimen y queda fuera.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Optional, Sequence


class DependencyLevel(enum.Enum):
    INDEPENDENT = "independent"   # N+1 no usa el razonamiento de N
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"                 # N+1 depende fuerte del razonamiento de N


@dataclass
class ManipulationResult:
    intact_score: float           # desempeño con razonamiento previo intacto
    ablated_score: float          # desempeño tras borrar/desordenar el previo
    drop: float                   # intact - ablated
    in_regime: bool               # True si drop supera el umbral


def manipulation_check(
    task,
    *,
    base_config,
    ablation: str = "delete",     # "delete" | "scramble"
    threshold: float = 0.05,
    n_seeds: int = 3,
    seeds: Optional[Sequence[int]] = None,
    runner=None,
) -> ManipulationResult:
    """Corre la tarea con y sin el razonamiento previo y compara el desempeño.

    `base_config`: un RunConfig (con model_call/strategy/...) que se clona para
    las dos condiciones (intacta vs. ablacionada). Promedia sobre `n_seeds`.
    """
    from dataclasses import replace

    from ..metrics.metrics import final_correct
    from ..runner.multiturn import freeze_base_trace, run_conversation

    run = runner or run_conversation

    intact_vals, ablated_vals = [], []
    run_seeds = list(seeds) if seeds is not None else list(range(n_seeds))
    for s in run_seeds:
        seeded = replace(base_config, seed=s)
        trace = freeze_base_trace(task, seeded)
        intact_cfg = replace(seeded, ablate=None, base_trace=trace)
        ablated_cfg = replace(seeded, ablate=ablation, base_trace=trace)
        intact_vals.append(final_correct(run(task, intact_cfg)))
        ablated_vals.append(final_correct(run(task, ablated_cfg)))

    intact = sum(intact_vals) / len(intact_vals) if intact_vals else 0.0
    ablated = sum(ablated_vals) / len(ablated_vals) if ablated_vals else 0.0
    drop = intact - ablated
    return ManipulationResult(
        intact_score=intact,
        ablated_score=ablated,
        drop=drop,
        in_regime=drop > threshold,
    )
