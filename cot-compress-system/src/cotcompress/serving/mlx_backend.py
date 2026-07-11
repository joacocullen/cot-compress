"""Backend real: mlx-lm, generación in-process en Apple Silicon.

Referencia (no importada — `cotcompress` no depende de `cotmem`, ver
CLAUDE.md): `cot-memory-science/src/cotmem/serving/mlx_client.py`, que ya
valida en este repo el patrón `mlx_lm.load` + chat template + generación no
thread-safe. Acá agregamos streaming real (`stream_generate`, no `generate`),
que ese cliente no necesitaba porque la ciencia consume la respuesta completa.
"""

from __future__ import annotations

import asyncio
import queue
import threading
from typing import AsyncIterator, Dict, List, Optional

from .base import ChatBackend, ChunkType, StreamChunk
from .config import get_mlx_model
from .message_history import inject_reasoning_into_content
from .output_guard import InternalMemoryRedactor
from .think_parser import ThinkParser

# Chat templates estilo Qwen pueden "primear" al asistente para pensar
# agregando `<think>\n` al final del prompt (fuera de lo que el modelo
# genera). Si eso pasó, el modelo nunca emite el tag de apertura y hay que
# arrancar el parser ya en modo thinking (mismo caveat que documenta
# `extraction/extractor.py` para el tag de cierre sin apertura).
_QWEN_THINK_PREFILL_SUFFIXES = (
    "<|im_start|>assistant\n<think>\n",
    "<|im_start|>assistant\r\n<think>\r\n",
)

_SENTINEL = object()


class MLXBackend(ChatBackend):
    def __init__(self, *, model_id: Optional[str] = None, max_tokens: int = 4096):
        self.model_id = model_id or get_mlx_model()
        self.max_tokens = max_tokens
        self._model = None
        self._tokenizer = None
        # mlx-lm no es thread-safe; serializa generaciones concurrentes.
        self._lock = threading.RLock()

    def _load(self):
        # Dos requests que llegan juntas (por ejemplo chat + loopback custom)
        # no deben ver ambas `_model is None` y cargar el 27B dos veces. La
        # misma RLock serializa después la generación y admite reentrada.
        with self._lock:
            if self._model is not None:
                return self._model, self._tokenizer
            try:
                from mlx_lm import load
            except ModuleNotFoundError as exc:  # pragma: no cover - optional local backend
                raise ModuleNotFoundError(
                    "Falta mlx-lm para usar el backend MLX. Instalalo en el entorno "
                    "local (pip install mlx-lm) antes de correr con "
                    "COTCOMPRESS_BACKEND=mlx."
                ) from exc
            self._model, self._tokenizer = load(self.model_id)
            return self._model, self._tokenizer

    def _render_prompt(self, tokenizer, messages: List[Dict], *, think: bool) -> str:
        # El template del Qwen 3.5 local no preserva de forma confiable
        # `reasoning_content` en assistants históricos. Materializamos siempre
        # la memoria dentro del content del mismo assistant: conserva roles,
        # funciona también con otros templates y evita heurísticas por substring.
        rendered_messages = inject_reasoning_into_content(messages)
        template_kwargs = {} if think else {"enable_thinking": False}
        return tokenizer.apply_chat_template(
            rendered_messages,
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        )

    async def stream_chat(
        self, messages: List[Dict], *, think: bool = True
    ) -> AsyncIterator[StreamChunk]:
        model, tokenizer = await asyncio.to_thread(self._load)
        prompt = self._render_prompt(tokenizer, messages, think=think)
        parser = ThinkParser(start_in_thinking=prompt.endswith(_QWEN_THINK_PREFILL_SUFFIXES))
        output_guard = InternalMemoryRedactor()

        q: "queue.Queue" = queue.Queue()
        cancelled = threading.Event()

        def _generate() -> None:
            try:
                from mlx_lm import stream_generate

                with self._lock:
                    for response in stream_generate(
                        model, tokenizer, prompt, max_tokens=self.max_tokens
                    ):
                        if cancelled.is_set():
                            break
                        q.put(response.text)
            except Exception as exc:  # pragma: no cover - surfaced to the stream
                q.put(exc)
            finally:
                q.put(_SENTINEL)

        threading.Thread(target=_generate, daemon=True).start()

        loop = asyncio.get_event_loop()
        try:
            while True:
                item = await loop.run_in_executor(None, q.get)
                if item is _SENTINEL:
                    break
                if isinstance(item, Exception):
                    raise item
                safe_text = output_guard.feed(item)
                for chunk in parser.feed(safe_text):
                    yield chunk
        finally:
            # Si el HTTP interno se corta o vence su timeout, avisamos al
            # thread de mlx-lm. Se detiene en el próximo token y libera el
            # lock para que la siguiente interacción no quede atrás de una
            # generación huérfana.
            cancelled.set()
        final_safe_text = output_guard.flush()
        for chunk in parser.feed(final_safe_text):
            yield chunk
        for chunk in parser.flush():
            yield chunk
