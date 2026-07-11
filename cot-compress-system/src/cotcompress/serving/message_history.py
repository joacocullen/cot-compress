"""Compatibilidad de memoria histórica entre chat templates."""

from __future__ import annotations

import copy
from typing import Dict, List


def inject_reasoning_into_content(messages: List[Dict]) -> List[Dict]:
    """Fallback portable cuando el backend ignora ``reasoning_content``.

    Mantiene la memoria dentro del mensaje ``assistant`` que la produjo y usa
    tags inequívocos para no confundirla con texto del usuario.
    """
    cloned = copy.deepcopy(messages or [])
    for message in cloned:
        if message.get("role") != "assistant":
            continue
        reasoning = message.pop("reasoning_content", None)
        if not isinstance(reasoning, str) or not reasoning.strip():
            continue
        content = str(message.get("content") or "")
        message["content"] = (
            "<assistant_internal_memory compressed=\"true\">\n"
            f"{reasoning.strip()}\n"
            "</assistant_internal_memory>\n\n"
            f"{content}"
        )
    return cloned
