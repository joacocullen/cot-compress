"""Ingress HTTP del chat: `POST /api/chat` (streaming NDJSON) + `/healthz`.

A diferencia de lo que describe ARCHITECTURE.md (proxy OpenAI-compatible
genérico `/v1/chat/completions`, con LiteLLM y reescritura de historial vía
`assembler.rewrite_history`), este endpoint es deliberadamente más chico: le
sirve al frontend propio de `frontend/`, una sola conversación a la vez.

Desde M2, el request incluye `strategy` (una de las 6 de
`compression.strategies`) y cada mensaje `assistant` puede traer su `thinking`
crudo + las compresiones que el frontend ya tiene cacheadas por estrategia
(`compressions`). Por cada turno previo sin cache para la estrategia activa,
se comprime acá (llamando al modelo si la estrategia lo requiere) y se emite
un evento `compression` — los que ya venían cacheados no se recalculan ni se
reemiten. La memoria resultante se reinyecta vía
`assembler.assemble_chat_messages`, que conserva el historial cronológico y liga
cada memoria comprimida al mensaje `assistant` que la produjo. Los backends
materializan esa memoria de forma compatible con su chat template.

Formato de streaming NDJSON: `{"type": "compression", "turn_index", "strategy",
"text", "ok", "fallback_reason", "input_tokens", "output_tokens"}` (una por
turno recién comprimido, antes de arrancar el turno nuevo), luego
`{"type": "thinking"|"content", "delta"}` y una línea final
`{"type": "done", "thinking", "content"}` con el texto completo ensamblado.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import AsyncIterator, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import FileResponse
from starlette.staticfiles import StaticFiles

from ..assembler.assembler import assemble_chat_messages
from ..compression import CompressionResult, CompressionSource, get_strategy
from ..compression.base import TurnReasoning
from ..compression.custom_strategy import (
    build_reasoning_bound_prompt,
    run_custom_strategy,
)
from ..serving import BackendStreamError, ChunkType, get_backend
from ..serving.llamacpp_backend import LlamaCppBackend
from ..serving.output_guard import InternalMemoryRedactor
from ..research.api import internal_router as research_internal_router
from ..research.api import router as research_router
from ..research.service import get_research_service, shutdown_research_service

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    try:
        yield
    finally:
        shutdown_research_service()


app = FastAPI(title="CoT-Compress Chat", lifespan=_lifespan)
app.include_router(research_router)
app.include_router(research_internal_router)

# Únicas 3 de las 6 estrategias que pueden usar un LLM para comprimir (ver
# compression/strategies.py); el resto ignora `llm_call` de todos modos.
_LLM_STRATEGIES = {"structured", "summary", "caveman"}
_MODEL_RESERVING_RUN_STATES = {
    "queued",
    "preflight",
    "running",
    "pause_requested",
    "finalizing",
    "cancelling",
}


class SPAStaticFiles(StaticFiles):
    """Sirve index.html en rutas de React Router, pero no tapa assets faltantes."""

    async def get_response(self, path: str, scope):
        try:
            response = await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code != 404 or Path(path).suffix:
                raise
            return FileResponse(Path(self.directory) / "index.html")
        if response.status_code == 404 and not Path(path).suffix:
            return FileResponse(Path(self.directory) / "index.html")
        return response


class CompressionIn(BaseModel):
    text: str
    ok: bool = True
    fallback_reason: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None


class ChatMessage(BaseModel):
    role: str
    content: str
    thinking: Optional[str] = None
    compressions: Optional[Dict[str, CompressionIn]] = None


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    strategy: str
    custom_code: Optional[str] = None


class CompressRequest(BaseModel):
    strategy: str
    thinking: str
    content: str = ""
    custom_code: Optional[str] = None


class InternalLlmCallRequest(BaseModel):
    prompt: str
    reasoning: Optional[str] = None
    reasoning_embedded: bool = False


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


def _approx_tokens(text: str) -> int:
    """Aproximación barata sin tokenizer real — mismo criterio que usa
    `MLXModelClient.count_tokens` en cotmem cuando no hay uno disponible."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _finalize_compression(result: CompressionResult, original: str) -> CompressionResult:
    """Completa, en un único lugar, los campos aproximados usados por la UI."""
    result.input_tokens = _approx_tokens(original)
    result.output_tokens = _approx_tokens(result.text)
    return result


def _compression_payload(result: CompressionResult) -> Dict:
    return {
        "strategy": result.strategy,
        "text": result.text,
        "ok": result.ok,
        "fallback_reason": result.fallback_reason,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
    }


async def _collect_llm_response(
    backend, prompt: str, *, stop_marker: Optional[str] = None
) -> str:
    """Corre `prompt` contra el backend activo y devuelve el texto final.

    Pide `think=False`: el compresor no necesita mostrar su propio
    razonamiento, y con este modelo dejarlo prendido puede hacer que gaste
    toda la respuesta "pensando" en cómo resumir sin nunca llegar a escribir
    el resultado en `content` (los prompts de compresión ya piden "sin
    preámbulo" en `content`, pero eso no controla el canal de thinking).
    Usado tanto por `_make_llm_call` (bridge síncrono, estrategias LLM del
    core) como por `POST /internal/llm_call` (loopback del subproceso de
    estrategias custom, ya corriendo en un handler async).
    """
    parts: List[str] = []
    stream_kwargs = {"think": False}
    if isinstance(backend, LlamaCppBackend):
        # La compresión es una transformación de datos, no una respuesta
        # creativa. Cero temperatura evita que el mismo CoT a veces conserve
        # "azul" y otras lo reemplace por "un color arbitrario".
        stream_kwargs["temperature"] = 0.0
    stream = backend.stream_chat(
        [{"role": "user", "content": prompt}],
        **stream_kwargs,
    )
    try:
        async for chunk in stream:
            if chunk.type == ChunkType.CONTENT:
                parts.append(chunk.delta)
                if stop_marker and stop_marker in "".join(parts):
                    break
    finally:
        close = getattr(stream, "aclose", None)
        if close is not None:
            await close()
    return "".join(parts)


async def _collect_until_client_disconnect(
    backend,
    prompt: str,
    request: Request,
    *,
    stop_marker: Optional[str] = None,
) -> str:
    """Cancela la generación si el subproceso custom cerró el loopback.

    Starlette no cancela necesariamente un endpoint que todavía está
    calculando cuando el cliente desaparece. Sin este polling, un timeout del
    custom podía dejar al 27B generando a puertas cerradas y bloquear la
    siguiente llamada.
    """
    task = asyncio.create_task(
        _collect_llm_response(backend, prompt, stop_marker=stop_marker)
    )
    try:
        while not task.done():
            done, _ = await asyncio.wait({task}, timeout=0.1)
            if task in done:
                return task.result()
            if await request.is_disconnected():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                raise HTTPException(status_code=499, detail="custom desconectado")
        return task.result()
    finally:
        if not task.done():
            task.cancel()


def _strip_reasoning_envelope(text: str) -> str:
    """Quita wrappers que algunos modelos copian del prompt pese a la orden.

    Solo toca una etiqueta que envuelva la salida completa; no altera markup
    que forme parte del razonamiento transformado.
    """
    value = text.strip()
    transformed = re.findall(
        r"<transformed_reasoning>\s*(.*?)\s*</transformed_reasoning>",
        value,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if transformed:
        value = transformed[-1].strip()
    elif re.search(r"<transformed_reasoning>", value, flags=re.IGNORECASE):
        value = re.split(
            r"<transformed_reasoning>", value, flags=re.IGNORECASE
        )[-1].strip()

    for tag in ("reasoning", "transformed_reasoning"):
        opening = f"<{tag}>"
        closing = f"</{tag}>"
        if value.lower().startswith(opening) and value.lower().endswith(closing):
            value = value[len(opening) : -len(closing)].strip()
            break

    # Compatibilidad con respuestas verbosas producidas antes del protocolo
    # delimitado. Sólo recortamos `Final Answer` si el prefijo evidencia que el
    # modelo estaba explicando la tarea de transformación.
    final_heading = list(
        re.finditer(r"(?im)^#{1,6}\s*Final (?:Answer|Translation|Output)\s*$", value)
    )
    if final_heading:
        last = final_heading[-1]
        prefix = value[: last.start()].lower()
        if any(
            marker in prefix
            for marker in (
                "translation task",
                "step-by-step translation",
                "i need to translate",
                "translation process",
            )
        ):
            value = value[last.end() :].strip()
    return value


def _make_llm_call(backend) -> Callable[[str], str]:
    """Adapta el backend de serving activo (async) a `llm_call: str -> str`
    (síncrono), que es lo que espera `CompressionStrategy.compress`."""

    def _call(prompt: str) -> str:
        return asyncio.run(_collect_llm_response(backend, prompt))

    return _call


async def _compress_turn(
    strategy: str,
    turn: TurnReasoning,
    backend,
    *,
    custom_code: Optional[str] = None,
    self_base_url: Optional[str] = None,
) -> CompressionResult:
    """Corre la compresión (síncrona/bloqueante) en un thread aparte para no
    bloquear el event loop de FastAPI. `custom` corre en su propio subproceso
    (ver `run_custom_strategy`), que también bloquea mientras espera."""
    if strategy == "custom":
        return await asyncio.to_thread(
            run_custom_strategy,
            custom_code or "",
            turn.cot,
            turn.answer,
            base_url=self_base_url,
        )
    llm_call = _make_llm_call(backend) if strategy in _LLM_STRATEGIES else None
    return await asyncio.to_thread(
        get_strategy(strategy).compress, turn, source=CompressionSource.SELF, llm_call=llm_call
    )


async def _safe_compress_turn(
    strategy: str,
    turn: TurnReasoning,
    backend,
    *,
    custom_code: Optional[str] = None,
    self_base_url: Optional[str] = None,
) -> CompressionResult:
    """Comprime sin permitir que una falla secundaria rompa el chat.

    Ante cualquier excepción preserva el razonamiento original y deja el error
    registrado en ``fallback_reason``. Las estrategias custom ya convierten sus
    errores esperables en resultados degradados; este guard también cubre fallas
    del backend y estrategias inválidas.
    """
    try:
        result = await _compress_turn(
            strategy,
            turn,
            backend,
            custom_code=custom_code,
            self_base_url=self_base_url,
        )
    except Exception as exc:
        result = CompressionResult(
            text=turn.cot,
            strategy=strategy,
            source=CompressionSource.SELF,
            ok=False,
            fallback_reason=f"{type(exc).__name__}: {exc}",
        )
    # El núcleo científico puede degradar a una regla extractiva. En el demo,
    # en cambio, un `ok=False` no debe reemplazar silenciosamente el CoT por
    # otra representación: preservamos el original y mostramos el warning.
    if not result.ok:
        result.text = turn.cot
    return _finalize_compression(result, turn.cot)


@app.post("/internal/llm_call")
async def internal_llm_call(
    request: InternalLlmCallRequest, http_request: Request
) -> Dict[str, str]:
    """Loopback usado por el subproceso de estrategias custom
    (`compression/custom_strategy.py`): el modelo activo vive cargado en este
    proceso (MLX en particular), así que el subproceso no puede llamarlo
    directo. No pensado para uso externo."""
    backend = get_backend()
    prompt = build_reasoning_bound_prompt(
        request.prompt,
        request.reasoning,
        reasoning_embedded=request.reasoning_embedded,
    )
    text = await _collect_until_client_disconnect(
        backend,
        prompt,
        http_request,
        stop_marker="</transformed_reasoning>",
    )
    return {"text": _strip_reasoning_envelope(text)}


@app.post("/api/compress")
async def compress(request: CompressRequest, http_request: Request) -> Dict:
    """Comprime el razonamiento de un turno ya generado.

    El frontend llama este endpoint apenas termina ``POST /api/chat``. Separar
    ambas operaciones permite cambiar la estrategia durante el streaming y
    comprimir con la selección más reciente, sin alterar la respuesta que ya se
    estaba generando.
    """
    backend = get_backend()
    turn = TurnReasoning(cot=request.thinking, answer=request.content)
    result = await _safe_compress_turn(
        request.strategy,
        turn,
        backend,
        custom_code=request.custom_code,
        self_base_url=_request_loopback_base_url(http_request),
    )
    return _compression_payload(result)


@app.post("/api/chat")
async def chat(request: ChatRequest, http_request: Request) -> StreamingResponse:
    backend = get_backend()
    if isinstance(backend, LlamaCppBackend):
        service = get_research_service()
        active_run = next(
            (
                run
                for run in service.list_runs()
                if run["state"] in _MODEL_RESERVING_RUN_STATES
            ),
            None,
        )
        if active_run:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "model_reserved",
                    "message": (
                        f"El modelo está reservado por la corrida {active_run['id']}. "
                        "Esperá a que termine o quede en pausa."
                    ),
                    "run_id": active_run["id"],
                },
            )
        if not service.runtime.status().get("healthy"):
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "model_runtime_unavailable",
                    "message": (
                        "llama-server no está disponible. Iniciá el runtime desde Entorno "
                        "antes de enviar."
                    ),
                },
                headers={"Retry-After": "2"},
            )
    if not await _backend_is_ready(backend):
        raise HTTPException(
            status_code=503,
            detail={
                "code": "model_runtime_unavailable",
                "message": (
                    "llama-server no está disponible. Iniciá el runtime desde Entorno "
                    "antes de enviar."
                ),
            },
            headers={"Retry-After": "2"},
        )
    strategy = request.strategy
    prior_messages = request.messages[:-1]
    history_messages = [m for m in prior_messages if m.role == "assistant"]
    current_prompt = request.messages[-1].content

    async def event_stream() -> AsyncIterator[bytes]:
        compressed: List[CompressionResult] = []

        for i, msg in enumerate(history_messages):
            cached = (msg.compressions or {}).get(strategy)
            if cached is not None:
                cres = CompressionResult(
                    text=cached.text,
                    strategy=strategy,
                    source=CompressionSource.SELF,
                    ok=cached.ok,
                    fallback_reason=cached.fallback_reason,
                    input_tokens=cached.input_tokens,
                    output_tokens=cached.output_tokens,
                )
            else:
                turn = TurnReasoning(cot=msg.thinking or "", answer=msg.content)
                cres = await _safe_compress_turn(
                    strategy,
                    turn,
                    backend,
                    custom_code=request.custom_code,
                    self_base_url=_request_loopback_base_url(http_request),
                )
                line = {
                    "type": "compression",
                    "turn_index": i,
                    **_compression_payload(cres),
                }
                yield (json.dumps(line) + "\n").encode()
            compressed.append(cres)

        model_messages = assemble_chat_messages(
            [message.model_dump() for message in prior_messages],
            compressed,
            current_prompt,
            strategy=strategy,
        )

        thinking_parts: List[str] = []
        content_parts: List[str] = []
        thinking_guard = InternalMemoryRedactor()
        content_guard = InternalMemoryRedactor()
        try:
            async for chunk in backend.stream_chat(model_messages):
                if chunk.type == ChunkType.THINKING:
                    safe_delta = thinking_guard.feed(chunk.delta)
                else:
                    safe_delta = content_guard.feed(chunk.delta)
                if not safe_delta:
                    continue
                if chunk.type == ChunkType.THINKING:
                    thinking_parts.append(safe_delta)
                else:
                    content_parts.append(safe_delta)
                line = {"type": chunk.type.value, "delta": safe_delta}
                yield (json.dumps(line) + "\n").encode()
        except BackendStreamError as exc:
            line = {
                "type": "error",
                "code": exc.code,
                "message": str(exc),
                "retryable": exc.retryable,
                "partial": bool(thinking_parts or content_parts),
            }
            yield (json.dumps(line) + "\n").encode()
            return

        for chunk_type, guard, parts in (
            (ChunkType.THINKING, thinking_guard, thinking_parts),
            (ChunkType.CONTENT, content_guard, content_parts),
        ):
            safe_delta = guard.flush()
            if not safe_delta:
                continue
            parts.append(safe_delta)
            line = {"type": chunk_type.value, "delta": safe_delta}
            yield (json.dumps(line) + "\n").encode()
        done = {
            "type": "done",
            "thinking": "".join(thinking_parts),
            "content": "".join(content_parts),
        }
        yield (json.dumps(done) + "\n").encode()

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


async def _backend_is_ready(backend) -> bool:
    health = getattr(backend, "health", None)
    if not callable(health):
        return True
    try:
        result = health()
        if inspect.isawaitable(result):
            result = await result
        return bool(result)
    except Exception:
        return False


def _request_loopback_base_url(request: Request) -> str:
    """Deriva el loopback real sin confiar en el header ``Host`` del cliente."""

    server = request.scope.get("server")
    port = int(server[1]) if server and len(server) > 1 else 8010
    return f"http://127.0.0.1:{port}"


# En desarrollo Vite sirve la SPA. En un build empaquetado, FastAPI la sirve y
# conserva deep-links como /runs/<id>/results al refrescar el navegador.
_FRONTEND_DIST = Path(__file__).resolve().parents[3] / "frontend" / "dist"
if (_FRONTEND_DIST / "index.html").is_file():
    app.mount("/", SPAStaticFiles(directory=_FRONTEND_DIST, html=True), name="frontend")
