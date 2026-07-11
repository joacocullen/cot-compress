"""Inyección de errores controlados en el CoT y detección de supervivencia.

Test de mecanismo (v2): para convertir la correlación (forma de la curva) en
evidencia causal del mecanismo de FILTRADO, inyectamos un paso erróneo pero
plausible en CoT_N y medimos (i) si cada estrategia c(·) lo preserva o lo
descarta, (ii) si retenerlo predice el fallo en el turno N+1.

La perilla de "noise ratio" (inspirada en seqBench) está en `inject_distractors`:
agrega hechos verdaderos pero irrelevantes para variar la proporción de ruido.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass
class ErrorInjection:
    original_cot: str
    corrupted_cot: str
    error_span: str        # el fragmento corrompido (para chequear supervivencia)
    kind: str              # "arithmetic" | "wrong_fact" | "invalid_step"


def _perturb(value: str, rng: random.Random) -> str:
    """Devuelve un número distinto pero plausible (mismo formato entero/decimal)."""
    if "." in value:
        f = float(value)
        delta = rng.choice([-1.0, 1.0]) * max(0.1, abs(f) * 0.1)
        return f"{f + delta:.1f}"
    n = int(value)
    delta = rng.choice([-2, -1, 1, 2]) or 1
    return str(n + delta)


def inject_error(cot: str, *, kind: str = "arithmetic", seed: Optional[int] = None) -> ErrorInjection:
    """Corrompe un paso del razonamiento de forma controlada y registra el span.

    `arithmetic`: cambia el RESULTADO de una cuenta (preferentemente tras un '=')
    por uno erróneo. Para otros `kind`, se inserta una afirmación inválida.
    """
    rng = random.Random(seed if seed is not None else 0)

    if kind == "arithmetic":
        # Preferir el número que sigue a un '=' (un resultado); si no, cualquier número.
        eq = list(re.finditer(r"=\s*(-?\d+(?:\.\d+)?)", cot))
        target = rng.choice(eq) if eq else None
        if target is None:
            nums = list(_NUM_RE.finditer(cot))
            if not nums:
                return ErrorInjection(cot, cot, "", kind)
            target = rng.choice(nums)
            start, end, orig = target.start(), target.end(), target.group(0)
        else:
            start, end = target.start(1), target.end(1)
            orig = target.group(1)
        new = _perturb(orig, rng)
        corrupted = cot[:start] + new + cot[end:]
        return ErrorInjection(cot, corrupted, new, kind)

    # wrong_fact / invalid_step: insertar una afirmación falsa al final de un paso.
    bogus = {
        "wrong_fact": " (nota: por lo tanto el total se duplica)",
        "invalid_step": " (entonces, sin justificación, el resultado es 0)",
    }.get(kind, " (paso inválido)")
    span = bogus.strip(" ()")
    lines = cot.splitlines() or [cot]
    i = rng.randrange(len(lines))
    lines[i] = lines[i] + bogus
    return ErrorInjection(cot, "\n".join(lines), span, kind)


def as_injector(kind: str = "arithmetic"):
    """Adapta `inject_error` a la firma que espera el runner: (cot, seed)->(cot', inj)."""

    def _inj(cot: str, *, seed: Optional[int] = None) -> Tuple[str, ErrorInjection]:
        inj = inject_error(cot, kind=kind, seed=seed)
        return inj.corrupted_cot, inj

    return _inj


def error_survives(compressed_text: str, injection: ErrorInjection) -> bool:
    """¿El error inyectado sobrevivió a la compresión c(·)?

    Para errores aritméticos, match del número exacto con bordes (evita matches
    espurios como '12' dentro de '120'). Para texto, substring normalizado.
    """
    span = (injection.error_span or "").strip()
    if not span:
        return False
    if injection.kind == "arithmetic":
        return re.search(rf"(?<!\d){re.escape(span)}(?!\d)", compressed_text) is not None
    return span.lower() in compressed_text.lower()


# --- Ruido controlado (seqBench-style) ---------------------------------------

_DISTRACTORS = [
    "El número 7 es primo.",
    "Un triángulo tiene tres lados.",
    "El agua hierve a 100 grados.",
    "Hay 60 minutos en una hora.",
    "El cuadrado de 5 es 25.",
]


def inject_distractors(cot: str, *, ratio: float = 0.5, seed: Optional[int] = None) -> str:
    """Agrega hechos verdaderos pero irrelevantes para subir el 'noise ratio'.

    `ratio` ≈ proporción de líneas distractoras a agregar respecto del CoT original.
    """
    rng = random.Random(seed if seed is not None else 0)
    lines: List[str] = cot.splitlines() or [cot]
    n_add = max(0, int(round(len(lines) * ratio)))
    for _ in range(n_add):
        pos = rng.randrange(len(lines) + 1)
        lines.insert(pos, rng.choice(_DISTRACTORS))
    return "\n".join(lines)
