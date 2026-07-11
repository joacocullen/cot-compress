"""Separa thinking/content de forma incremental a medida que llega texto crudo.

Versión streaming-aware del criterio de `extraction.extractor.extract`: ese
extractor opera sobre texto completo ya generado; acá no podemos esperar a
tener todo el texto porque hay que emitir deltas a medida que llegan tokens.
Maneja tags `<think>`/`</think>` partidos entre llamadas a `feed()` (p.ej.
"<thi" en un chunk y "nk>" en el siguiente).

Limitación conocida (igual que documenta `extractor.py`): si el modelo nunca
emite el tag de apertura porque el chat template ya "primeó" al asistente
para pensar, un parser que arranca en modo contenido no puede detectarlo
retroactivamente. Los backends que controlan el prompt (MLX) pueden pasar
`start_in_thinking=True` cuando saben que primearon ese prefill; los que no
(Ollama, vía fallback) degradan a la misma limitación que ya acepta el core.
"""

from __future__ import annotations

from typing import List

from .base import ChunkType, StreamChunk

_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"


class ThinkParser:
    def __init__(self, *, start_in_thinking: bool = False):
        self._in_thinking = start_in_thinking
        self._buffer = ""

    def feed(self, chunk: str) -> List[StreamChunk]:
        self._buffer += chunk
        out: List[StreamChunk] = []
        while True:
            tag = _CLOSE_TAG if self._in_thinking else _OPEN_TAG
            idx = self._buffer.find(tag)
            if idx == -1:
                safe_len = _safe_emit_length(self._buffer, tag)
                if safe_len:
                    out.append(self._chunk(self._buffer[:safe_len]))
                    self._buffer = self._buffer[safe_len:]
                break
            if idx:
                out.append(self._chunk(self._buffer[:idx]))
            self._buffer = self._buffer[idx + len(tag):]
            self._in_thinking = tag == _OPEN_TAG
        return out

    def flush(self) -> List[StreamChunk]:
        """Vaciar lo que quede en el buffer al terminar el stream."""
        if not self._buffer:
            return []
        out = [self._chunk(self._buffer)]
        self._buffer = ""
        return out

    def _chunk(self, text: str) -> StreamChunk:
        kind = ChunkType.THINKING if self._in_thinking else ChunkType.CONTENT
        return StreamChunk(type=kind, delta=text)


def _safe_emit_length(buffer: str, tag: str) -> int:
    """Cuánto de `buffer` se puede emitir ya sin arriesgar cortar `tag` a la mitad."""
    max_check = min(len(tag) - 1, len(buffer))
    for i in range(max_check, 0, -1):
        if tag.startswith(buffer[-i:]):
            return len(buffer) - i
    return len(buffer)
