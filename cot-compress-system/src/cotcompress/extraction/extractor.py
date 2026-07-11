"""Separa CoT de respuesta a partir de la salida cruda del modelo."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# Modelos abiertos tipo R1 delimitan el razonamiento con <think>...</think>.
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


@dataclass
class ExtractionResult:
    cot: str               # razonamiento crudo ("" si no fue expuesto)
    answer: str            # respuesta final
    had_explicit_cot: bool  # False -> el proveedor ocultó el razonamiento


def extract(raw_text: str, *, reasoning_field: Optional[str] = None) -> ExtractionResult:
    """Extrae (cot, answer) de la salida.

    `reasoning_field`: si el proveedor devolvió el razonamiento en un campo
    estructurado aparte (p.ej. reasoning_content), pasarlo acá.
    """
    if reasoning_field is not None:
        return ExtractionResult(cot=reasoning_field, answer=raw_text, had_explicit_cot=True)

    m = _THINK_RE.search(raw_text)
    if m:
        cot = m.group(1).strip()
        answer = _THINK_RE.sub("", raw_text).strip()
        return ExtractionResult(cot=cot, answer=answer, had_explicit_cot=True)

    # Some open reasoning models emit the closing tag but omit the opening tag
    # when the chat template already primed the assistant to think.
    if "</think>" in raw_text:
        cot, answer = raw_text.split("</think>", 1)
        return ExtractionResult(cot=cot.strip(), answer=answer.strip(), had_explicit_cot=True)

    # Proveedor ocultó el razonamiento: solo tenemos respuesta.
    return ExtractionResult(cot="", answer=raw_text.strip(), had_explicit_cot=False)
