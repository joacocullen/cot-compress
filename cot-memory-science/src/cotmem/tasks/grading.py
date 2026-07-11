"""Verificación programática de respuestas STEM (GSM8K numérico, MATH boxed).

Sin LLM: extrae el valor final de la respuesta del modelo y lo compara con la
referencia. Es lo que da la señal de "correcto/incorrecto" por turno al runner.
"""

from __future__ import annotations

import re
from typing import Optional

_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_final_number(text: str) -> Optional[float]:
    """Devuelve el último número del texto (tolera $, %, comas de miles)."""
    if not text:
        return None
    cleaned = text.replace("$", " ").replace("%", " ")
    matches = _NUM_RE.findall(cleaned)
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", ""))
    except ValueError:
        return None


def extract_boxed(text: str) -> Optional[str]:
    r"""Extrae el contenido del último \boxed{...} (formato MATH), balanceando llaves."""
    if not text:
        return None
    idx = text.rfind(r"\boxed{")
    if idx == -1:
        return None
    i = idx + len(r"\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(c)
        i += 1
    return "".join(out).strip()


def grade_gsm8k(prediction: str, reference) -> bool:
    """Compara numéricamente (tolerancia relativa pequeña)."""
    ref = reference if isinstance(reference, (int, float)) else extract_final_number(str(reference))
    pred = extract_final_number(prediction)
    if ref is None or pred is None:
        return False
    return abs(pred - ref) <= 1e-4 + 1e-4 * abs(ref)


def grade_math(prediction: str, reference) -> bool:
    """Compara la respuesta boxed; cae a comparación numérica si aplica."""
    ref = str(reference).strip()
    pred_boxed = extract_boxed(prediction)
    if pred_boxed is not None and _norm(pred_boxed) == _norm(ref):
        return True
    return grade_gsm8k(prediction, ref)


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s).replace("\\,", "").replace("$", "").lower()


def grade(prediction: str, reference, *, kind: str = "gsm8k") -> bool:
    if kind == "math":
        return grade_math(prediction, reference)
    return grade_gsm8k(prediction, reference)
