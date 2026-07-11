"""Modelo de costo computacional para la decision preserve-vs-discard en agentes multiturno.

Portado de la rama ``feat/preserve-thinking-tau2-eval`` (Juan Wisznia),
``preserve-thinking-eval/theory/cost_model.py``. Derivacion completa: ver
``THEORY.md`` en esa rama. En una linea, la frontera que separa las dos
politicas para el razonamiento del turno previo en un loop agentico
request-por-turno es

    (sum_r)^2  =  K * sum_a ,      K = N_active / (f * n_layers * d_model)

donde ``sum_r`` / ``sum_a`` son los tokens acumulados de razonamiento /
respuesta de la conversacion y ``f`` es la fraccion de capas que usan
atencion completa (softmax).

- Transformer denso puro: ``f = 1`` y ``N_active = N_total``.
- MoE: ``N_active`` es la cantidad de parametros activos (no el total).
- Hibrido (GatedDeltaNet + atencion, p.ej. Qwen3.5/3.6): ``f < 1`` porque las
  capas lineales mantienen un estado de tamano fijo y no pagan el costo que
  crece con el contexto -- solo las capas de atencion completa pagan el
  termino cuadratico. Verificado ``f = 1/4`` a partir de
  ``full_attention_interval = 4``.

Por encima de la frontera (``(sum_r)^2 > K*sum_a``) descartar el razonamiento
es mas barato; por debajo, preservarlo lo es. Esto es solo el eje de COSTO --
no dice nada sobre la calidad de la respuesta (ver ``EVALUATION.md`` en la
rama original).

``spec_qwen36_35b_a3b()``: validado contra el ``config.json`` real del
snapshot local ``mlx-community/Qwen3.6-35B-A3B-4bit`` -- 40 capas, hidden
2048, ``layer_types = ([linear_attention]*3 + [full_attention]) * 10`` ->
``f = 0.25``, MoE de 256 expertos/8 activos + 1 compartido ~= 3B parametros
activos. Coincide exacto con el registry original de Juan
(``REGISTRY["qwen35-36-35b-a3b"]``, K ~= 146,484); no hace falta un spec
nuevo, solo se expone el getter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Arch = Literal["dense", "moe", "hybrid"]
Decision = Literal["preserve", "discard"]


@dataclass(frozen=True)
class ModelSpec:
    """Spec arquitectonico inmutable necesario para ubicar la frontera preserve/discard.

    Invariantes (validados en ``__post_init__``): ``n_active_params > 0``,
    ``n_layers > 0``, ``d_model > 0``, ``0 < attn_fraction <= 1``.

    ``attn_fraction`` (f) es la fraccion de capas que usan atencion softmax
    completa. Los transformers densos y MoE puros tienen ``f = 1``. Los
    hibridos (GDN/lineal + atencion) tienen ``f < 1``; solo las capas de
    atencion completa pagan el costo cuadratico del razonamiento retenido.
    """

    name: str
    n_active_params: int
    n_layers: int
    d_model: int
    attn_fraction: float = 1.0
    kind: Arch = "dense"

    def __post_init__(self) -> None:
        if self.n_active_params <= 0:
            raise ValueError("n_active_params must be positive")
        if self.n_layers <= 0:
            raise ValueError("n_layers must be positive")
        if self.d_model <= 0:
            raise ValueError("d_model must be positive")
        if not 0.0 < self.attn_fraction <= 1.0:
            raise ValueError("attn_fraction must be in (0, 1]")

    @property
    def alpha(self) -> float:
        """FLOPs de pesos por token (forward pass): ``~2 * N_active``."""
        return 2.0 * self.n_active_params

    @property
    def beta(self) -> float:
        """FLOPs de atencion por par (query, key), sumado sobre las capas de atencion completa."""
        return 4.0 * self.attn_fraction * self.n_layers * self.d_model

    @property
    def crossover_k(self) -> float:
        """Coeficiente de frontera ``K`` en ``(sum_r)^2 = K * sum_a``.

        ``K = N_active / (f * n_layers * d_model) = 2 * alpha / beta``. Un
        ``K`` mas grande empuja la frontera hacia arriba: el modelo puede
        preservar razonamiento durante conversaciones mas largas.
        """
        return self.n_active_params / (self.attn_fraction * self.n_layers * self.d_model)


def delta_cost(spec: ModelSpec, sum_r: float, sum_a: float) -> float:
    """Devuelve ``C_discard - C_preserve`` (FLOPs) para una conversacion.

    Args:
        spec: el spec arquitectonico del modelo.
        sum_r: tokens de razonamiento (``<think>``) acumulados en la conversacion (Sum r_i).
        sum_a: tokens de respuesta del asistente acumulados en la conversacion (Sum a_i).

    Returns:
        > 0  -> descartar cuesta mas  -> PRESERVE es la politica mas barata.
        < 0  -> preservar cuesta mas  -> DISCARD es la politica mas barata.
        == 0 -> las dos politicas cuestan lo mismo (en la frontera).

    Precondiciones: ``sum_r >= 0`` y ``sum_a >= 0`` (si no, lanza ``ValueError``).
    """
    if sum_r < 0 or sum_a < 0:
        raise ValueError("sum_r and sum_a must be non-negative")
    cost_discard = spec.alpha * sum_a
    cost_preserve = spec.beta * (sum_r**2) / 2.0
    return cost_discard - cost_preserve


def decide(spec: ModelSpec, sum_r: float, sum_a: float) -> Decision:
    """Politica mas barata para la forma de conversacion dada. Los empates resuelven a 'preserve'."""
    return "discard" if delta_cost(spec, sum_r, sum_a) < 0 else "preserve"


def breakeven_reasoning(spec: ModelSpec, sum_a: float) -> float:
    """Presupuesto de razonamiento ``sum_r`` donde ambas politicas cuestan igual, dado ``sum_a``.

    Por debajo de este ``sum_r`` -> preserve es mas barato; por encima ->
    discard es mas barato. Es igual a ``sqrt(K * sum_a)``. Precondicion:
    ``sum_a >= 0``.
    """
    if sum_a < 0:
        raise ValueError("sum_a must be non-negative")
    return math.sqrt(spec.crossover_k * sum_a)


# Specs verificados. El hibrido ``f = 1/4`` confirmado a partir del
# ``config.json`` real (``full_attention_interval = 4``: una capa de atencion
# completa cada cuatro, el resto GatedDeltaNet). Ver THEORY.md seccion 6 en la
# rama original.
REGISTRY: dict[str, ModelSpec] = {
    "qwen3-1.7b": ModelSpec("Qwen3-1.7B (dense)", 1_700_000_000, 28, 2048, 1.0, "dense"),
    "qwen-7b": ModelSpec("Qwen-7B (dense)", 7_600_000_000, 28, 3584, 1.0, "dense"),
    "llama-70b": ModelSpec("Llama-70B (dense)", 70_000_000_000, 80, 8192, 1.0, "dense"),
    "mixtral-8x7b": ModelSpec(
        "Mixtral 8x7B (MoE, 13B act)", 13_000_000_000, 32, 4096, 1.0, "moe"
    ),
    "deepseek-v3": ModelSpec(
        "DeepSeek-V3 (MoE, 37B act)", 37_000_000_000, 61, 7168, 1.0, "moe"
    ),
    "qwen3-next-80b-a3b": ModelSpec(
        "Qwen3-Next-80B-A3B (hybrid f=1/4)", 3_000_000_000, 48, 2048, 0.25, "hybrid"
    ),
    "qwen35-36-35b-a3b": ModelSpec(
        "Qwen3.5/3.6-35B-A3B (hybrid f=1/4)", 3_000_000_000, 40, 2048, 0.25, "hybrid"
    ),
}


def spec_qwen36_35b_a3b() -> ModelSpec:
    """Spec verificado de Qwen3.6-35B-A3B (mismo objeto que ``REGISTRY["qwen35-36-35b-a3b"]``).

    Validado contra el ``config.json`` real del snapshot MLX local usado en
    esta corrida: 40 capas, hidden 2048, ``layer_types`` con patron
    ``([linear_attention]*3 + [full_attention]) * 10`` (una de cada cuatro
    capas es atencion completa -> ``f = 0.25``), MoE de 256 expertos/8
    activos + 1 compartido -> ~3B parametros activos. Coincide exacto con el
    registry de Juan Wisznia (K ~= 146,484), asi que no se agrega un spec
    nuevo -- este getter solo expone la entrada existente por nombre.
    """
    return REGISTRY["qwen35-36-35b-a3b"]


def _demo() -> None:
    """Imprime el coeficiente de frontera por modelo y decisiones para dos formas de conversacion."""
    print(f"{'model':<40}{'kind':<8}{'K':>12}")
    print("-" * 60)
    for spec in REGISTRY.values():
        print(f"{spec.name:<40}{spec.kind:<8}{spec.crossover_k:>12,.0f}")

    shapes = [("GSM8K-ish", 3_000.0, 2_000.0), ("AIME-ish", 22_000.0, 1_500.0)]
    for label, sum_r, sum_a in shapes:
        print(f"\n{label}: sum_r={sum_r:,.0f}  sum_a={sum_a:,.0f}")
        for spec in REGISTRY.values():
            print(f"    {spec.name:<40} -> {decide(spec, sum_r, sum_a).upper()}")


if __name__ == "__main__":
    _demo()
