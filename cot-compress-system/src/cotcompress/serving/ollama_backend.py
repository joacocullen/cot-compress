"""Backend real: Ollama vía HTTP (`/api/chat`, streaming NDJSON nativo)."""

from __future__ import annotations

import json
from typing import AsyncIterator, Dict, List, Optional

import httpx

from .base import ChatBackend, ChunkType, StreamChunk
from .config import get_ollama_host, get_ollama_model
from .message_history import inject_reasoning_into_content
from .output_guard import InternalMemoryRedactor
from .think_parser import ThinkParser


class OllamaBackend(ChatBackend):
    """Habla con un Ollama corriendo local (`ollama serve`, puerto 11434).

    Pide `think: true`: en modelos que lo soportan, Ollama separa el
    razonamiento en `message.thinking` y la respuesta en `message.content` por
    cada línea del stream. Si el modelo/versión instalada no lo soporta, todo
    llega en `content` (potencialmente con tags `<think>` literales) y cae al
    `ThinkParser` compartido.
    """

    def __init__(self, *, host: Optional[str] = None, model: Optional[str] = None):
        self.host = (host or get_ollama_host()).rstrip("/")
        self.model = model or get_ollama_model()

    async def stream_chat(
        self, messages: List[Dict], *, think: bool = True
    ) -> AsyncIterator[StreamChunk]:
        payload = {
            "model": self.model,
            # La API de Ollama no garantiza soporte para el campo no estándar
            # `reasoning_content` histórico. Lo hacemos explícito dentro del
            # mensaje assistant correspondiente, preservando los roles.
            "messages": inject_reasoning_into_content(messages),
            "stream": True,
            "think": think,
        }
        native_mode: Optional[bool] = None
        parser = ThinkParser()
        output_guard = InternalMemoryRedactor()
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST", f"{self.host}/api/chat", json=payload
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    message = data.get("message") or {}
                    if native_mode is None and message:
                        native_mode = "thinking" in message
                    if native_mode:
                        thinking = message.get("thinking") or ""
                        if thinking:
                            yield StreamChunk(type=ChunkType.THINKING, delta=thinking)
                        content = output_guard.feed(message.get("content") or "")
                        if content:
                            yield StreamChunk(type=ChunkType.CONTENT, delta=content)
                    else:
                        content = output_guard.feed(message.get("content") or "")
                        if content:
                            for chunk in parser.feed(content):
                                yield chunk
        final_content = output_guard.flush()
        if native_mode:
            if final_content:
                yield StreamChunk(type=ChunkType.CONTENT, delta=final_content)
        else:
            for chunk in parser.feed(final_content):
                yield chunk
            for chunk in parser.flush():
                yield chunk
