"""Backend OpenAI-compatible para el único runtime Pro: llama.cpp local."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from .base import BackendStreamError, ChatBackend, ChunkType, StreamChunk
from .config import get_llamacpp_host, get_llamacpp_model
from .output_guard import InternalMemoryRedactor
from .think_parser import ThinkParser

LLAMA_GENERATION_LOCK = threading.Lock()
logger = logging.getLogger(__name__)


async def acquire_generation_lock() -> None:
    """Adquiere sin dejar un thread huérfano que tome el lock tras cancelación."""
    while True:
        if LLAMA_GENERATION_LOCK.acquire(blocking=False):
            return
        await asyncio.sleep(0.05)


class LlamaCppBackend(ChatBackend):
    """Cliente streaming con prompt-cache y telemetría de llama-server.

    Cada perfil fija su formato de reasoning. Toleramos tanto ``<think>`` crudo
    dentro de content como builds/perfiles que entregan
    ``reasoning_content``/``reasoning`` por separado.
    """

    _generation_lock = LLAMA_GENERATION_LOCK

    def __init__(
        self,
        *,
        host: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 0.6,
    ):
        self.host = (host or get_llamacpp_host()).rstrip("/")
        # Un valor explícito queda fijo (práctico para tests/embeddings). La
        # instancia normal se cachea, así que debe releer el alias sincronizado
        # por RuntimeManager en cada request para soportar cambios de modelo.
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.last_usage: dict[str, Any] = {}
        self.last_timings: dict[str, Any] = {}

    async def stream_chat(
        self,
        messages: List[Dict],
        *,
        think: bool = True,
        temperature: Optional[float] = None,
    ) -> AsyncIterator[StreamChunk]:
        payload: dict[str, Any] = {
            "model": self.model or get_llamacpp_model(),
            "messages": messages,
            "stream": True,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens,
            "cache_prompt": True,
            "chat_template_kwargs": {
                "enable_thinking": bool(think),
                "preserve_thinking": bool(think),
            },
            "stream_options": {"include_usage": True},
        }
        parser = ThinkParser()
        output_guard = InternalMemoryRedactor()
        saw_native_reasoning = False
        self.last_usage = {}
        self.last_timings = {}

        await acquire_generation_lock()
        try:
            try:
                async with httpx.AsyncClient(timeout=None) as client:
                    async with client.stream(
                        "POST", f"{self.host}/v1/chat/completions", json=payload
                    ) as response:
                        response.raise_for_status()
                        async for raw_line in response.aiter_lines():
                            if not raw_line or raw_line.startswith(":"):
                                continue
                            line = raw_line[5:].strip() if raw_line.startswith("data:") else raw_line
                            if line == "[DONE]":
                                break
                            try:
                                data = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(data.get("usage"), dict):
                                self.last_usage = data["usage"]
                            if isinstance(data.get("timings"), dict):
                                self.last_timings = data["timings"]
                            choices = data.get("choices") or []
                            if not choices:
                                continue
                            delta = choices[0].get("delta") or {}
                            reasoning = (
                                delta.get("reasoning_content") or delta.get("reasoning") or ""
                            )
                            if reasoning:
                                saw_native_reasoning = True
                                yield StreamChunk(type=ChunkType.THINKING, delta=str(reasoning))
                            content = output_guard.feed(str(delta.get("content") or ""))
                            if not content:
                                continue
                            if saw_native_reasoning:
                                yield StreamChunk(type=ChunkType.CONTENT, delta=content)
                            else:
                                for chunk in parser.feed(content):
                                    yield chunk
            except httpx.HTTPError as exc:
                logger.warning("llama.cpp interrumpió el stream: %s", type(exc).__name__)
                raise BackendStreamError(
                    "El modelo local dejó de responder. Revisá el runtime en Entorno y volvé a intentar."
                ) from exc
        finally:
            self._generation_lock.release()

        final = output_guard.flush()
        if saw_native_reasoning:
            if final:
                yield StreamChunk(type=ChunkType.CONTENT, delta=final)
        else:
            for chunk in parser.feed(final):
                yield chunk
            for chunk in parser.flush():
                yield chunk

    async def health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=2) as client:
                response = await client.get(f"{self.host}/health")
            return response.status_code == 200
        except Exception:
            return False
