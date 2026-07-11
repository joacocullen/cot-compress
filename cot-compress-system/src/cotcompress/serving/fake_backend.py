"""Backend canned: sin red ni modelo real. Para tests y para probar el
endpoint end-to-end con `COTCOMPRESS_BACKEND=fake`."""

from __future__ import annotations

import asyncio
from typing import AsyncIterator, Dict, List

from .base import ChatBackend, ChunkType, StreamChunk

_THINKING = "Pensando en voz alta sobre la pregunta del usuario."
_CONTENT = "Esta es una respuesta de prueba del backend fake."


class FakeBackend(ChatBackend):
    async def stream_chat(
        self, messages: List[Dict], *, think: bool = True
    ) -> AsyncIterator[StreamChunk]:
        for word in _THINKING.split(" "):
            yield StreamChunk(type=ChunkType.THINKING, delta=word + " ")
            await asyncio.sleep(0)
        for word in _CONTENT.split(" "):
            yield StreamChunk(type=ChunkType.CONTENT, delta=word + " ")
            await asyncio.sleep(0)
