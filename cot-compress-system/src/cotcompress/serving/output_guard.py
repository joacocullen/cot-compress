"""Guardas de salida para metadata reservada del historial.

La memoria comprimida se materializa dentro de mensajes históricos del
asistente para backends cuyos chat templates ignoran ``reasoning_content``.
El modelo debe poder leerla, pero nunca convertir ese canal interno en texto
visible. Este módulo aplica esa frontera de forma incremental, incluso cuando
las etiquetas llegan partidas entre tokens.
"""

from __future__ import annotations

from typing import Iterable


_OPEN_PREFIX = "<assistant_internal_memory"
_CLOSE_PREFIX = "</assistant_internal_memory"
_RESERVED_PREFIXES = (_OPEN_PREFIX, _CLOSE_PREFIX)


class InternalMemoryRedactor:
    """Elimina bloques reservados completos de un stream de texto.

    El comportamiento es deliberadamente *fail closed*: si aparece una
    apertura y el modelo nunca genera el cierre, se descarta todo lo posterior.
    Es preferible perder el final de una respuesta anómala antes que mostrar
    razonamiento interno. Las etiquetas huérfanas de cierre también se quitan.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._inside_memory = False

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buffer += chunk
        visible: list[str] = []

        while self._buffer:
            lowered = self._buffer.lower()

            if self._inside_memory:
                close_at = _find_tag_prefix(lowered, _CLOSE_PREFIX)
                if close_at < 0:
                    # Todo lo confirmado pertenece al bloque privado. Sólo
                    # retenemos un posible comienzo partido de la etiqueta de
                    # cierre para reconocerlo en el próximo token.
                    keep = _partial_suffix_length(lowered, (_CLOSE_PREFIX,))
                    self._buffer = self._buffer[-keep:] if keep else ""
                    break

                close_end = self._buffer.find(">", close_at + len(_CLOSE_PREFIX))
                if close_end < 0:
                    self._buffer = self._buffer[close_at:]
                    break

                self._buffer = self._buffer[close_end + 1 :]
                self._inside_memory = False
                continue

            tag_at, is_closing = _next_reserved_tag(lowered)
            if tag_at < 0:
                safe_length = len(self._buffer) - _partial_suffix_length(
                    lowered, _RESERVED_PREFIXES
                )
                if safe_length:
                    visible.append(self._buffer[:safe_length])
                    self._buffer = self._buffer[safe_length:]
                break

            if tag_at:
                visible.append(self._buffer[:tag_at])

            prefix = _CLOSE_PREFIX if is_closing else _OPEN_PREFIX
            tag_end = self._buffer.find(">", tag_at + len(prefix))
            if tag_end < 0:
                self._buffer = self._buffer[tag_at:]
                break

            tag = self._buffer[tag_at : tag_end + 1]
            self._buffer = self._buffer[tag_end + 1 :]
            if not is_closing and not tag.rstrip().endswith("/>"):
                self._inside_memory = True

        return "".join(visible)

    def flush(self) -> str:
        """Vacía texto visible; nunca libera un bloque o tag incompleto."""
        if self._inside_memory:
            self._buffer = ""
            return ""

        lowered = self._buffer.lower()
        if any(prefix.startswith(lowered) for prefix in _RESERVED_PREFIXES):
            # Es un posible tag reservado truncado al final del stream.
            self._buffer = ""
            return ""

        visible = self._buffer
        self._buffer = ""
        return visible


def _next_reserved_tag(lowered: str) -> tuple[int, bool]:
    candidates = []
    for prefix, is_closing in (
        (_OPEN_PREFIX, False),
        (_CLOSE_PREFIX, True),
    ):
        position = _find_tag_prefix(lowered, prefix)
        if position >= 0:
            candidates.append((position, is_closing))
    return min(candidates, default=(-1, False), key=lambda item: item[0])


def _find_tag_prefix(value: str, prefix: str) -> int:
    """Encuentra el nombre exacto del tag, sin confundir prefijos parecidos."""
    start = 0
    while True:
        position = value.find(prefix, start)
        if position < 0:
            return -1
        boundary = position + len(prefix)
        if boundary == len(value) or value[boundary] in " \t\r\n>/":
            return position
        start = position + 1


def _partial_suffix_length(value: str, prefixes: Iterable[str]) -> int:
    """Largo del sufijo que todavía podría completar un tag reservado."""
    best = 0
    for prefix in prefixes:
        max_check = min(len(value), len(prefix) - 1)
        for length in range(max_check, 0, -1):
            if prefix.startswith(value[-length:]):
                best = max(best, length)
                break
    return best
