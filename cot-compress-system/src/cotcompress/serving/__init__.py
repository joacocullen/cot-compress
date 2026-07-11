"""Backends de serving modulares (Ollama / MLX / fake), seleccionados por config.

Uso: `get_backend()` devuelve la instancia activa según `COTCOMPRESS_BACKEND`
(ver `config.py`). Las instancias se cachean por nombre porque cargar un
modelo MLX es costoso y debe persistir entre requests dentro del mismo
proceso del servidor.
"""

from __future__ import annotations

import threading
from typing import Dict, Optional

from .base import BackendStreamError, ChatBackend, ChunkType, StreamChunk
from .config import get_backend_name

__all__ = ["BackendStreamError", "ChatBackend", "ChunkType", "StreamChunk", "get_backend"]

_INSTANCES: Dict[str, ChatBackend] = {}
_INSTANCES_LOCK = threading.Lock()


def get_backend(name: Optional[str] = None) -> ChatBackend:
    name = name or get_backend_name()
    with _INSTANCES_LOCK:
        if name not in _INSTANCES:
            _INSTANCES[name] = _build_backend(name)
        return _INSTANCES[name]


def _build_backend(name: str) -> ChatBackend:
    if name == "fake":
        from .fake_backend import FakeBackend

        return FakeBackend()
    if name == "ollama":
        from .ollama_backend import OllamaBackend

        return OllamaBackend()
    if name == "mlx":
        from .mlx_backend import MLXBackend

        return MLXBackend()
    if name in {"llama", "llamacpp", "llama.cpp"}:
        from .llamacpp_backend import LlamaCppBackend

        return LlamaCppBackend()
    raise ValueError(
        f"Backend de serving desconocido: {name!r}. Opciones: fake, ollama, mlx, llamacpp"
    )
