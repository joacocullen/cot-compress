"""Telemetría: tokens, costo y latencia por turno y por conversación.

Alimenta el contador en vivo de la UI y el frente costo-desempeño que también
usa la parte científica. STUB.
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class TurnMetrics:
    conversation_id: str
    turn_idx: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    compression_tokens: int = 0   # overhead de la llamada de compresión
    saved_tokens: int = 0         # vs. reinyectar el CoT completo
    cost_usd: float = 0.0
    latency_ms: float = 0.0


@dataclass
class Telemetry:
    records: List[TurnMetrics] = field(default_factory=list)

    def record(self, m: TurnMetrics) -> None:
        self.records.append(m)

    def summary(self, conversation_id: str) -> Dict:
        # TODO: agregados por conversación (totales y ahorro acumulado).
        raise NotImplementedError
