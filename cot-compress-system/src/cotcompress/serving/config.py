"""Configuración del backend de serving vía variables de entorno.

Mismo patrón que `COTMEM_BACKEND` en la ciencia (`cotmem/sweep.py`): una
variable de entorno selecciona el backend, sin acoplar `cotcompress` a
`cotmem` (la dependencia va en un solo sentido, ver CLAUDE.md).
"""

from __future__ import annotations

import os

DEFAULT_BACKEND = "mlx"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen3.5:4b"
DEFAULT_MLX_MODEL = "mlx-community/Qwen3.5-4B-4bit"
# Base URL del propio servidor (no de Ollama/MLX): usada por el subproceso de
# estrategias custom para llamar de vuelta a POST /internal/llm_call, ya que el
# modelo vive cargado en el proceso principal (ver custom_strategy.py).
DEFAULT_SELF_BASE_URL = "http://127.0.0.1:8010"


def get_backend_name() -> str:
    return os.environ.get("COTCOMPRESS_BACKEND", DEFAULT_BACKEND)


def get_ollama_host() -> str:
    return os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)


def get_ollama_model() -> str:
    return os.environ.get("COTCOMPRESS_MODEL", DEFAULT_OLLAMA_MODEL)


def get_mlx_model() -> str:
    return os.environ.get("COTCOMPRESS_MLX_MODEL", DEFAULT_MLX_MODEL)


def get_self_base_url() -> str:
    return os.environ.get("COTCOMPRESS_SELF_URL", DEFAULT_SELF_BASE_URL)
