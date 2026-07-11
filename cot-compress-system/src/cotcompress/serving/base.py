"""Contrato del backend de serving: tipos comunes a Ollama/MLX/fake.

Este archivo define el *seam* entre el endpoint HTTP (`api/server.py`) y los
backends concretos. Todos hablan el mismo protocolo: un generador async de
`StreamChunk`, sin importar de dónde salga el texto (HTTP a Ollama, generación
in-process con mlx-lm, o texto canned para tests).
"""

from __future__ import annotations

import enum
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator, Dict, List


class ChunkType(str, enum.Enum):
    THINKING = "thinking"
    CONTENT = "content"


@dataclass
class StreamChunk:
    """Un delta de texto emitido durante la generación."""

    type: ChunkType
    delta: str


class ChatBackend(ABC):
    """Un backend de serving local. Implementar `stream_chat`.

    `messages` es una lista de `{"role": "user"|"assistant", "content": str}`.
    `think`: si el modelo debe usar su modo de razonamiento extendido. Se
    apaga para llamadas internas (p. ej. el compresor de `api/server.py`) que
    no necesitan mostrar su propio razonamiento — con este modelo, dejarlo
    prendido ahí puede hacer que gaste toda la respuesta "pensando" en cómo
    resumir y nunca llegue a escribir el resultado en `content`.
    """

    @abstractmethod
    def stream_chat(self, messages: List[Dict], *, think: bool = True) -> AsyncIterator[StreamChunk]:
        raise NotImplementedError
