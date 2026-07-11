"""Smoke tests de los backends de serving (sin red ni modelo real)."""

import asyncio
import sys
import threading
import time
import types

import httpx
import pytest

from cotcompress.serving.base import BackendStreamError, ChunkType
from cotcompress.serving.fake_backend import FakeBackend
from cotcompress.serving.mlx_backend import MLXBackend
from cotcompress.serving.ollama_backend import OllamaBackend
from cotcompress.serving.llamacpp_backend import LLAMA_GENERATION_LOCK, LlamaCppBackend
from cotcompress.serving.output_guard import InternalMemoryRedactor
from cotcompress.serving.think_parser import ThinkParser


def _joined(chunks, kind: ChunkType) -> str:
    return "".join(c.delta for c in chunks if c.type == kind)


async def _collect(aiter):
    return [chunk async for chunk in aiter]


# --- ThinkParser --------------------------------------------------------------


def test_think_parser_tags_completos_en_un_solo_feed():
    p = ThinkParser()
    chunks = p.feed("<think>razono</think>respuesta")
    assert _joined(chunks, ChunkType.THINKING) == "razono"
    assert _joined(chunks, ChunkType.CONTENT) == "respuesta"


def test_think_parser_tag_partido_entre_chunks():
    p = ThinkParser()
    chunks = []
    for piece in ["<thi", "nk>razo", "no</th", "ink>resp", "uesta"]:
        chunks += p.feed(piece)
    chunks += p.flush()
    assert _joined(chunks, ChunkType.THINKING) == "razono"
    assert _joined(chunks, ChunkType.CONTENT) == "respuesta"


def test_think_parser_sin_tags():
    p = ThinkParser()
    chunks = p.feed("todo es respuesta directa") + p.flush()
    assert _joined(chunks, ChunkType.CONTENT) == "todo es respuesta directa"
    assert _joined(chunks, ChunkType.THINKING) == ""


def test_think_parser_cierre_sin_apertura_con_start_in_thinking():
    # Mismo edge case que ya documenta extraction/extractor.py: el chat
    # template "primeó" al asistente para pensar, así que el modelo nunca
    # emite el tag de apertura.
    p = ThinkParser(start_in_thinking=True)
    chunks = p.feed("razono") + p.feed("</think>respuesta")
    assert _joined(chunks, ChunkType.THINKING) == "razono"
    assert _joined(chunks, ChunkType.CONTENT) == "respuesta"


# --- InternalMemoryRedactor ---------------------------------------------------


def test_output_guard_quita_bloque_completo_y_conserva_respuesta():
    guard = InternalMemoryRedactor()
    text = guard.feed(
        '<assistant_internal_memory compressed="true">secreto</assistant_internal_memory>Respuesta'
    ) + guard.flush()
    assert text == "Respuesta"


def test_output_guard_funciona_con_tags_partidos_entre_tokens():
    guard = InternalMemoryRedactor()
    pieces = [
        "Antes ",
        "<assi",
        'stant_internal_memory compressed="true"',
        ">secreto",
        " que no debe salir</assistant_internal_",
        "memory>",
        " después",
    ]
    text = "".join(guard.feed(piece) for piece in pieces) + guard.flush()
    assert text == "Antes  después"
    assert "secreto" not in text


def test_output_guard_es_case_insensitive_y_quita_cierre_huerfano():
    guard = InternalMemoryRedactor()
    text = guard.feed(
        "uno</ASSISTANT_INTERNAL_MEMORY><ASSISTANT_INTERNAL_MEMORY>privado"
        "</Assistant_Internal_Memory>dos"
    ) + guard.flush()
    assert text == "unodos"


def test_output_guard_falla_cerrado_si_el_bloque_no_termina():
    guard = InternalMemoryRedactor()
    text = guard.feed("visible<assistant_internal_memory>no filtrar nunca") + guard.flush()
    assert text == "visible"


def test_output_guard_no_modifica_texto_normal():
    guard = InternalMemoryRedactor()
    text = guard.feed(
        "respuesta normal con <assistant_internal_memoryless> sin metadata"
    ) + guard.flush()
    assert text == "respuesta normal con <assistant_internal_memoryless> sin metadata"


# --- FakeBackend ---------------------------------------------------------------


def test_fake_backend_emite_thinking_y_content():
    chunks = asyncio.run(_collect(FakeBackend().stream_chat([{"role": "user", "content": "hola"}])))
    assert _joined(chunks, ChunkType.THINKING)
    assert _joined(chunks, ChunkType.CONTENT)


# --- OllamaBackend ---------------------------------------------------------------


class _FakeResponse:
    def __init__(self, lines):
        self._lines = lines

    def raise_for_status(self):
        pass

    async def aiter_lines(self):
        for line in self._lines:
            yield line


class _FakeStreamCtx:
    def __init__(self, lines):
        self._lines = lines

    async def __aenter__(self):
        return _FakeResponse(self._lines)

    async def __aexit__(self, *exc):
        return False


class _FakeAsyncClient:
    def __init__(self, lines):
        self._lines = lines

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def stream(self, method, url, json=None):
        return _FakeStreamCtx(self._lines)


def _patch_httpx(monkeypatch, lines):
    monkeypatch.setattr(
        "cotcompress.serving.ollama_backend.httpx.AsyncClient",
        lambda **kw: _FakeAsyncClient(lines),
    )


def test_ollama_backend_modo_nativo(monkeypatch):
    lines = [
        '{"message": {"role": "assistant", "content": "", "thinking": "raz"}, "done": false}',
        '{"message": {"role": "assistant", "content": "", "thinking": "ono"}, "done": false}',
        '{"message": {"role": "assistant", "content": "resp"}, "done": false}',
        '{"message": {"role": "assistant", "content": "uesta"}, "done": false}',
        '{"done": true}',
    ]
    _patch_httpx(monkeypatch, lines)
    chunks = asyncio.run(
        _collect(OllamaBackend(model="qwen3.5:4b").stream_chat([{"role": "user", "content": "hola"}]))
    )
    assert _joined(chunks, ChunkType.THINKING) == "razono"
    assert _joined(chunks, ChunkType.CONTENT) == "respuesta"


def test_ollama_backend_think_false_no_pide_thinking(monkeypatch):
    captured = {}

    class _CapturingClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def stream(self, method, url, json=None):
            captured["payload"] = json
            return _FakeStreamCtx(
                ['{"message": {"role": "assistant", "content": "resp"}, "done": false}', '{"done": true}']
            )

    monkeypatch.setattr(
        "cotcompress.serving.ollama_backend.httpx.AsyncClient", lambda **kw: _CapturingClient()
    )
    asyncio.run(
        _collect(
            OllamaBackend(model="qwen3.5:4b").stream_chat(
                [{"role": "user", "content": "hola"}], think=False
            )
        )
    )
    assert captured["payload"]["think"] is False


def test_ollama_materializa_memoria_en_el_assistant_y_preserva_roles(monkeypatch):
    captured = {}

    class CapturingClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def stream(self, method, url, json=None):
            captured["payload"] = json
            return _FakeStreamCtx(
                ['{"message": {"role": "assistant", "content": "azul"}, "done": false}']
            )

    monkeypatch.setattr(
        "cotcompress.serving.ollama_backend.httpx.AsyncClient",
        lambda **kw: CapturingClient(),
    )
    messages = [
        {"role": "system", "content": "memoria interna"},
        {"role": "user", "content": "Elegí un color"},
        {
            "role": "assistant",
            "content": "Listo",
            "reasoning_content": ".- --.. ..- .-..",
        },
        {"role": "user", "content": "¿Cuál?"},
    ]

    asyncio.run(_collect(OllamaBackend(model="qwen3.5:4b").stream_chat(messages)))

    rendered = captured["payload"]["messages"]
    assert [message["role"] for message in rendered] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert "reasoning_content" not in rendered[2]
    assert "<assistant_internal_memory" in rendered[2]["content"]
    assert ".- --.. ..- .-.." in rendered[2]["content"]
    assert ".- --.. ..- .-.." not in rendered[1]["content"]


def test_ollama_backend_fallback_a_tags(monkeypatch):
    # Ollama/modelo sin soporte nativo de `thinking`: todo viene en `content`.
    lines = [
        '{"message": {"role": "assistant", "content": "<think>raz"}, "done": false}',
        '{"message": {"role": "assistant", "content": "ono</think>resp"}, "done": false}',
        '{"message": {"role": "assistant", "content": "uesta"}, "done": false}',
        '{"done": true}',
    ]
    _patch_httpx(monkeypatch, lines)
    chunks = asyncio.run(
        _collect(OllamaBackend(model="qwen3.5:4b").stream_chat([{"role": "user", "content": "hola"}]))
    )
    assert _joined(chunks, ChunkType.THINKING) == "razono"
    assert _joined(chunks, ChunkType.CONTENT) == "respuesta"


def test_ollama_backend_no_expone_memoria_interna_generada(monkeypatch):
    lines = [
        '{"message": {"role": "assistant", "content": "<assistant_internal_", "thinking": ""}, "done": false}',
        '{"message": {"role": "assistant", "content": "memory>secreto</assistant_internal_memory>Respuesta", "thinking": ""}, "done": false}',
        '{"done": true}',
    ]
    _patch_httpx(monkeypatch, lines)
    chunks = asyncio.run(
        _collect(OllamaBackend(model="qwen3.5:4b").stream_chat([{"role": "user", "content": "hola"}]))
    )
    assert _joined(chunks, ChunkType.CONTENT) == "Respuesta"


# --- llama.cpp ---------------------------------------------------------------


def test_llamacpp_stream_usa_alias_cache_y_captura_timings(monkeypatch):
    captured = {}
    lines = [
        'data: {"choices":[{"delta":{"content":"<think>raz"}}]}',
        'data: {"choices":[{"delta":{"content":"ono</think>resp"}}]}',
        'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12},"timings":{"cache_n":4,"prompt_n":6}}',
        "data: [DONE]",
    ]

    class CapturingClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def stream(self, method, url, json=None):
            captured["url"] = url
            captured["payload"] = json
            return _FakeStreamCtx(lines)

    monkeypatch.setattr(
        "cotcompress.serving.llamacpp_backend.httpx.AsyncClient",
        lambda **kwargs: CapturingClient(),
    )
    backend = LlamaCppBackend(host="http://127.0.0.1:8080", model="fixed-alias")
    chunks = asyncio.run(_collect(backend.stream_chat([{"role": "user", "content": "hola"}])))
    assert _joined(chunks, ChunkType.THINKING) == "razono"
    assert _joined(chunks, ChunkType.CONTENT) == "resp"
    assert captured["payload"]["model"] == "fixed-alias"
    assert captured["payload"]["cache_prompt"] is True
    assert captured["payload"]["chat_template_kwargs"]["preserve_thinking"] is True
    assert backend.last_usage["total_tokens"] == 12
    assert backend.last_timings == {"cache_n": 4, "prompt_n": 6}


def test_llamacpp_stream_acepta_reasoning_content_nativo_deepseek(monkeypatch):
    lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"Elegí AZUL"}}]}',
        'data: {"choices":[{"delta":{"content":"LISTO"}}]}',
        "data: [DONE]",
    ]

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def stream(self, method, url, json=None):
            return _FakeStreamCtx(lines)

    monkeypatch.setattr(
        "cotcompress.serving.llamacpp_backend.httpx.AsyncClient",
        lambda **kwargs: Client(),
    )
    chunks = asyncio.run(
        _collect(
            LlamaCppBackend(model="profile-27b").stream_chat(
                [{"role": "user", "content": "pensá un color"}]
            )
        )
    )
    assert _joined(chunks, ChunkType.THINKING) == "Elegí AZUL"
    assert _joined(chunks, ChunkType.CONTENT) == "LISTO"


def test_llamacpp_singleton_relee_alias_despues_de_cambiar_runtime(monkeypatch):
    aliases = []

    class CapturingClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def stream(self, method, url, json=None):
            aliases.append(json["model"])
            return _FakeStreamCtx(["data: [DONE]"])

    monkeypatch.setattr(
        "cotcompress.serving.llamacpp_backend.httpx.AsyncClient",
        lambda **kwargs: CapturingClient(),
    )
    backend = LlamaCppBackend(host="http://127.0.0.1:8080")
    monkeypatch.setenv("COTCOMPRESS_LLAMA_MODEL", "profile-35b")
    asyncio.run(_collect(backend.stream_chat([{"role": "user", "content": "uno"}])))
    monkeypatch.setenv("COTCOMPRESS_LLAMA_MODEL", "profile-27b")
    asyncio.run(_collect(backend.stream_chat([{"role": "user", "content": "dos"}])))
    assert aliases == ["profile-35b", "profile-27b"]


def test_llamacpp_cancel_mientras_espera_lock_no_lo_filtra():
    assert LLAMA_GENERATION_LOCK.acquire(blocking=False)

    async def run():
        backend = LlamaCppBackend()
        task = asyncio.create_task(_collect(backend.stream_chat([{"role": "user", "content": "x"}])))
        await asyncio.sleep(0.06)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    try:
        asyncio.run(run())
    finally:
        LLAMA_GENERATION_LOCK.release()
    assert LLAMA_GENERATION_LOCK.acquire(blocking=False)
    LLAMA_GENERATION_LOCK.release()


def test_llamacpp_sanitiza_error_de_red_y_siempre_libera_lock(monkeypatch):
    class BrokenStream:
        async def __aenter__(self):
            raise httpx.ReadError("socket roto")

        async def __aexit__(self, *exc):
            return False

    class BrokenClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def stream(self, method, url, json=None):
            return BrokenStream()

    monkeypatch.setattr(
        "cotcompress.serving.llamacpp_backend.httpx.AsyncClient",
        lambda **kwargs: BrokenClient(),
    )
    backend = LlamaCppBackend()

    with pytest.raises(BackendStreamError, match="modelo local dejó de responder"):
        asyncio.run(_collect(backend.stream_chat([{"role": "user", "content": "hola"}])))

    assert LLAMA_GENERATION_LOCK.acquire(blocking=False)
    LLAMA_GENERATION_LOCK.release()


# --- MLXBackend ---------------------------------------------------------------


def _fake_mlx_module(*, primed: bool, pieces):
    mod = types.ModuleType("mlx_lm")

    class _FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            suffix = "<|im_start|>assistant\n<think>\n" if primed else ""
            return "PROMPT" + suffix

    def load(model_id):
        return "fake-model", _FakeTokenizer()

    class _Resp:
        def __init__(self, text):
            self.text = text

    def stream_generate(model, tokenizer, prompt, max_tokens=None, **kwargs):
        for piece in pieces:
            yield _Resp(piece)

    mod.load = load
    mod.stream_generate = stream_generate
    return mod


def _patch_mlx(monkeypatch, *, primed: bool, pieces):
    mod = _fake_mlx_module(primed=primed, pieces=pieces)
    monkeypatch.setitem(sys.modules, "mlx_lm", mod)


def test_mlx_backend_splits_thinking_from_content(monkeypatch):
    _patch_mlx(monkeypatch, primed=False, pieces=["<think>", "razono", "</think>", "respuesta"])
    backend = MLXBackend(model_id="fake/model")
    chunks = asyncio.run(_collect(backend.stream_chat([{"role": "user", "content": "hola"}])))
    assert _joined(chunks, ChunkType.THINKING) == "razono"
    assert _joined(chunks, ChunkType.CONTENT) == "respuesta"


def test_mlx_backend_arranca_en_thinking_si_el_prompt_ya_primeo_el_tag(monkeypatch):
    _patch_mlx(monkeypatch, primed=True, pieces=["razono sin tag", "</think>", "respuesta"])
    backend = MLXBackend(model_id="fake/model")
    chunks = asyncio.run(_collect(backend.stream_chat([{"role": "user", "content": "hola"}])))
    assert _joined(chunks, ChunkType.THINKING) == "razono sin tag"
    assert _joined(chunks, ChunkType.CONTENT) == "respuesta"


def test_mlx_backend_no_expone_memoria_interna_generada(monkeypatch):
    _patch_mlx(
        monkeypatch,
        primed=False,
        pieces=[
            "<assistant_internal_memory compressed=\"true\">",
            "secreto",
            "</assistant_internal_memory>",
            "Respuesta",
        ],
    )
    backend = MLXBackend(model_id="fake/model")
    chunks = asyncio.run(_collect(backend.stream_chat([{"role": "user", "content": "hola"}])))
    assert _joined(chunks, ChunkType.CONTENT) == "Respuesta"


def test_mlx_backend_think_false_pasa_enable_thinking_false(monkeypatch):
    mod = types.ModuleType("mlx_lm")
    captured = {}

    class _FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            captured["kwargs"] = kwargs
            return "PROMPT"

    def load(model_id):
        return "fake-model", _FakeTokenizer()

    class _Resp:
        def __init__(self, text):
            self.text = text

    def stream_generate(model, tokenizer, prompt, max_tokens=None, **kwargs):
        yield _Resp("respuesta")

    mod.load = load
    mod.stream_generate = stream_generate
    monkeypatch.setitem(sys.modules, "mlx_lm", mod)

    backend = MLXBackend(model_id="fake/model")
    asyncio.run(_collect(backend.stream_chat([{"role": "user", "content": "hola"}], think=False)))
    assert captured["kwargs"].get("enable_thinking") is False


def test_mlx_render_materializa_memoria_historica_en_assistant():
    captured = {}

    class TokenizerQueIgnoraReasoningContent:
        def apply_chat_template(self, messages, **kwargs):
            captured["messages"] = messages
            return "\n".join(
                f"{message['role']}: {message.get('content', '')}" for message in messages
            )

    messages = [
        {"role": "user", "content": "Pensá azul sin decirlo"},
        {
            "role": "assistant",
            "content": "Listo",
            "reasoning_content": ".- --.. ..- .-..",
        },
        {"role": "user", "content": "¿Cuál?"},
    ]
    prompt = MLXBackend(model_id="fake/model")._render_prompt(
        TokenizerQueIgnoraReasoningContent(), messages, think=True
    )

    assert prompt.count(".- --.. ..- .-..") == 1
    assert "<assistant_internal_memory" in prompt
    assert "reasoning_content" not in captured["messages"][1]
    assert captured["messages"][0]["content"] == "Pensá azul sin decirlo"


def test_mlx_backend_carga_una_sola_vez_con_requests_concurrentes(monkeypatch):
    mod = types.ModuleType("mlx_lm")
    load_count = 0

    def load(model_id):
        nonlocal load_count
        load_count += 1
        time.sleep(0.05)  # abre la ventana de carrera que existía sin el lock
        return object(), object()

    mod.load = load
    monkeypatch.setitem(sys.modules, "mlx_lm", mod)
    backend = MLXBackend(model_id="fake/model")
    results = []

    threads = [threading.Thread(target=lambda: results.append(backend._load())) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert load_count == 1
    assert len(results) == 2
    assert results[0] == results[1]


def test_mlx_backend_detiene_thread_si_el_consumidor_cancela(monkeypatch):
    mod = types.ModuleType("mlx_lm")
    stopped = threading.Event()

    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return "PROMPT"

    class Response:
        text = "token"

    def load(model_id):
        return object(), FakeTokenizer()

    def stream_generate(model, tokenizer, prompt, max_tokens=None):
        try:
            for _ in range(10_000):
                time.sleep(0.001)
                yield Response()
        finally:
            stopped.set()

    mod.load = load
    mod.stream_generate = stream_generate
    monkeypatch.setitem(sys.modules, "mlx_lm", mod)
    backend = MLXBackend(model_id="fake/model")

    async def consume_one_then_close():
        stream = backend.stream_chat(
            [{"role": "user", "content": "hola"}], think=False
        )
        await anext(stream)
        await stream.aclose()

    asyncio.run(consume_one_then_close())

    assert stopped.wait(timeout=1)
