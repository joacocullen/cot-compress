"""Smoke test del endpoint /api/chat con el backend fake (sin red ni modelo)."""

import json
import os

import pytest

os.environ["COTCOMPRESS_BACKEND"] = "fake"

from fastapi.testclient import TestClient

import cotcompress.api.server as server_module
from cotcompress.api.server import app
from cotcompress.serving import BackendStreamError, ChunkType, StreamChunk

client = TestClient(app)


def test_healthz():
    assert client.get("/healthz").json() == {"status": "ok"}


def test_compress_turno_terminado_devuelve_resultado_y_tokens():
    response = client.post(
        "/api/compress",
        json={
            "strategy": "full_cot",
            "thinking": "abc",
            "content": "respuesta que se conserva aparte",
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result == {
        "strategy": "full_cot",
        "text": "abc",
        "ok": True,
        "fallback_reason": None,
        "input_tokens": 1,
        "output_tokens": 1,
    }


def test_compress_discard_mide_cien_por_ciento_de_reduccion():
    result = client.post(
        "/api/compress",
        json={"strategy": "discard", "thinking": "razonamiento", "content": "42"},
    ).json()

    assert result["input_tokens"] > 0
    assert result["output_tokens"] == 0
    assert result["text"] == ""


def test_compress_estrategia_llm_usa_el_backend_activo():
    result = client.post(
        "/api/compress",
        json={
            "strategy": "summary",
            "thinking": "pensaba mucho antes de responder",
            "content": "42",
        },
    ).json()

    assert result["strategy"] == "summary"
    assert result["text"]
    assert result["ok"] is True
    assert result["input_tokens"] > 0
    assert result["output_tokens"] > 0


def test_compress_custom_ejecuta_codigo_sobre_el_reasoning():
    result = client.post(
        "/api/compress",
        json={
            "strategy": "custom",
            "thinking": "razonamiento custom",
            "content": "respuesta que no debe transformarse",
            "custom_code": "def compress(reasoning):\n    return reasoning.upper()\n",
        },
    ).json()

    assert result["strategy"] == "custom"
    assert result["text"] == "RAZONAMIENTO CUSTOM"
    assert result["ok"] is True


def test_compress_custom_usa_el_puerto_real_del_request(monkeypatch):
    captured = {}

    def fake_run(code, cot, answer, *, timeout=None, base_url=None):
        captured.update(
            code=code,
            cot=cot,
            answer=answer,
            base_url=base_url,
        )
        return server_module.CompressionResult(
            text="蓝色",
            strategy="custom",
            source=server_module.CompressionSource.SELF,
            ok=True,
        )

    monkeypatch.setattr(server_module, "run_custom_strategy", fake_run)
    with TestClient(app, base_url="http://127.0.0.1:8123") as port_client:
        result = port_client.post(
            "/api/compress",
            json={
                "strategy": "custom",
                "thinking": "Elegí azul.",
                "content": "Listo.",
                "custom_code": (
                    "def compress(reasoning):\n"
                    "    return llm_call('Traducí a mandarín')\n"
                ),
            },
        ).json()

    assert result["text"] == "蓝色"
    assert captured["base_url"] == "http://127.0.0.1:8123"


def test_compress_falla_degradando_sin_perder_el_razonamiento(monkeypatch):
    async def explode(*args, **kwargs):
        raise RuntimeError("modelo caído")

    monkeypatch.setattr(server_module, "_compress_turn", explode)
    result = client.post(
        "/api/compress",
        json={"strategy": "summary", "thinking": "razonamiento original", "content": "42"},
    ).json()

    assert result["text"] == "razonamiento original"
    assert result["ok"] is False
    assert "RuntimeError: modelo caído" in result["fallback_reason"]
    assert result["input_tokens"] == result["output_tokens"]


def test_compress_fallback_del_core_tambien_preserva_el_original(monkeypatch):
    async def degraded(*args, **kwargs):
        return server_module.CompressionResult(
            text="fallback por reglas",
            strategy="summary",
            source=server_module.CompressionSource.SELF,
            ok=False,
            fallback_reason="resumen vacío del modelo",
        )

    monkeypatch.setattr(server_module, "_compress_turn", degraded)
    result = client.post(
        "/api/compress",
        json={"strategy": "summary", "thinking": "CoT original íntegro", "content": "42"},
    ).json()

    assert result["text"] == "CoT original íntegro"
    assert result["ok"] is False
    assert result["input_tokens"] == result["output_tokens"]


def test_internal_llm_call_liga_reasoning_y_descarta_thinking_del_compresor(monkeypatch):
    captured = {}

    class CapturingBackend:
        async def stream_chat(self, messages, *, think=True):
            captured["messages"] = messages
            captured["think"] = think
            yield StreamChunk(type=ChunkType.THINKING, delta="meta razonamiento")
            yield StreamChunk(
                type=ChunkType.CONTENT,
                delta="<reasoning>The user asked for a color.</reasoning>",
            )

    monkeypatch.setattr(server_module, "get_backend", lambda: CapturingBackend())
    response = client.post(
        "/internal/llm_call",
        json={
            "prompt": "Traducí a inglés",
            "reasoning": "El usuario pidió un color.",
        },
    )

    assert response.json() == {"text": "The user asked for a color."}
    assert captured["think"] is False
    effective_prompt = captured["messages"][0]["content"]
    assert "Traducí a inglés" in effective_prompt
    assert "El usuario pidió un color." in effective_prompt
    assert "<transformed_reasoning>" in effective_prompt
    assert "meta razonamiento" not in response.json()["text"]


def test_compresor_llamacpp_usa_temperatura_cero():
    captured = {}

    class CapturingLlamaBackend(server_module.LlamaCppBackend):
        async def stream_chat(self, messages, *, think=True, temperature=None):
            captured.update(
                messages=messages,
                think=think,
                temperature=temperature,
            )
            yield StreamChunk(type=ChunkType.CONTENT, delta="resultado")

    result = server_module.asyncio.run(
        server_module._collect_llm_response(CapturingLlamaBackend(), "comprimí")
    )

    assert result == "resultado"
    assert captured["think"] is False
    assert captured["temperature"] == 0.0


def test_internal_llm_call_extrae_solo_bloque_transformado_y_corta_el_stream(monkeypatch):
    stopped = False

    class VerboseBackend:
        async def stream_chat(self, messages, *, think=True):
            nonlocal stopped
            try:
                yield StreamChunk(type=ChunkType.CONTENT, delta="Voy a explicar.\n")
                yield StreamChunk(
                    type=ChunkType.CONTENT,
                    delta="<transformed_reasoning>\nThe user chose BLUE.\n",
                )
                yield StreamChunk(
                    type=ChunkType.CONTENT,
                    delta="</transformed_reasoning>",
                )
                yield StreamChunk(type=ChunkType.CONTENT, delta="NO DEBE ENTRAR")
            finally:
                stopped = True

    monkeypatch.setattr(server_module, "get_backend", lambda: VerboseBackend())
    response = client.post(
        "/internal/llm_call",
        json={"prompt": "Traducí a inglés", "reasoning": "Elegí azul."},
    )

    assert response.json() == {"text": "The user chose BLUE."}
    assert stopped is True


def test_limpia_formato_verboso_legacy_de_traduccion():
    verbose = """# Translation Task: Spanish to English

I need to translate the given Spanish text to English.

## Step-by-Step Translation

Sentence 1: explicación innecesaria.

## Final Answer

The user asked me to think of a color. I will choose: BLUE.
"""

    assert server_module._strip_reasoning_envelope(verbose) == (
        "The user asked me to think of a color. I will choose: BLUE."
    )


def test_collect_interno_cancela_si_custom_se_desconecta():
    cancelled = False

    class DisconnectingRequest:
        async def is_disconnected(self):
            return True

    class WaitingBackend:
        async def stream_chat(self, messages, *, think=True):
            nonlocal cancelled
            try:
                while True:
                    await server_module.asyncio.sleep(1)
                    yield StreamChunk(type=ChunkType.CONTENT, delta="tarde")
            finally:
                cancelled = True

    async def run():
        try:
            await server_module._collect_until_client_disconnect(
                WaitingBackend(), "prompt", DisconnectingRequest()
            )
        except server_module.HTTPException as exc:
            assert exc.status_code == 499
        else:
            raise AssertionError("debía cancelar al detectar la desconexión")

    server_module.asyncio.run(run())
    assert cancelled is True


def test_chat_streams_ndjson_thinking_y_content():
    body = {"strategy": "discard", "messages": [{"role": "user", "content": "hola"}]}
    with client.stream("POST", "/api/chat", json=body) as response:
        lines = [json.loads(line) for line in response.iter_lines() if line]

    assert lines[-1]["type"] == "done"
    assert lines[-1]["thinking"]
    assert lines[-1]["content"]
    assert any(line["type"] == "thinking" for line in lines[:-1])
    assert any(line["type"] == "content" for line in lines[:-1])


def test_chat_rechaza_antes_del_stream_si_el_backend_no_esta_listo(monkeypatch):
    stream_started = False

    class UnhealthyBackend:
        async def health(self):
            return False

        async def stream_chat(self, messages, *, think=True):
            nonlocal stream_started
            stream_started = True
            yield StreamChunk(type=ChunkType.CONTENT, delta="no debería ejecutarse")

    monkeypatch.setattr(server_module, "get_backend", lambda: UnhealthyBackend())
    response = client.post(
        "/api/chat",
        json={
            "strategy": "full_cot",
            "messages": [{"role": "user", "content": "hola"}],
        },
    )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "2"
    assert response.json()["detail"] == {
        "code": "model_runtime_unavailable",
        "message": (
            "llama-server no está disponible. Iniciá el runtime desde Entorno "
            "antes de enviar."
        ),
    }
    assert stream_started is False


@pytest.mark.parametrize("emit_partial", [False, True])
def test_chat_convierte_corte_del_modelo_en_evento_ndjson_final(monkeypatch, emit_partial):
    class InterruptedBackend:
        async def health(self):
            return True

        async def stream_chat(self, messages, *, think=True):
            if emit_partial:
                yield StreamChunk(type=ChunkType.CONTENT, delta="respuesta parcial")
            raise BackendStreamError("El modelo local se cortó.")

    monkeypatch.setattr(server_module, "get_backend", lambda: InterruptedBackend())
    with client.stream(
        "POST",
        "/api/chat",
        json={
            "strategy": "full_cot",
            "messages": [{"role": "user", "content": "hola"}],
        },
    ) as response:
        lines = [json.loads(line) for line in response.iter_lines() if line]

    assert response.status_code == 200
    assert lines[-1] == {
        "type": "error",
        "code": "model_stream_interrupted",
        "message": "El modelo local se cortó.",
        "retryable": True,
        "partial": emit_partial,
    }
    assert not any(line["type"] == "done" for line in lines)
    if emit_partial:
        assert lines[0] == {"type": "content", "delta": "respuesta parcial"}


def test_chat_comprime_turno_previo_sin_cache():
    body = {
        "strategy": "full_cot",
        "messages": [
            {"role": "user", "content": "primera pregunta"},
            {
                "role": "assistant",
                "content": "42",
                "thinking": "pensaba en el problema paso a paso",
            },
            {"role": "user", "content": "segunda pregunta"},
        ],
    }
    with client.stream("POST", "/api/chat", json=body) as response:
        lines = [json.loads(line) for line in response.iter_lines() if line]

    compression_events = [line for line in lines if line["type"] == "compression"]
    assert len(compression_events) == 1
    ev = compression_events[0]
    assert ev["turn_index"] == 0
    assert ev["strategy"] == "full_cot"
    assert ev["text"] == "pensaba en el problema paso a paso"
    assert ev["ok"] is True


def test_chat_no_recalcula_compresion_ya_cacheada():
    body = {
        "strategy": "full_cot",
        "messages": [
            {"role": "user", "content": "primera pregunta"},
            {
                "role": "assistant",
                "content": "42",
                "thinking": "pensaba en el problema",
                "compressions": {"full_cot": {"text": "ya comprimido antes", "ok": True}},
            },
            {"role": "user", "content": "segunda pregunta"},
        ],
    }
    with client.stream("POST", "/api/chat", json=body) as response:
        lines = [json.loads(line) for line in response.iter_lines() if line]

    assert not any(line["type"] == "compression" for line in lines)


def test_chat_usa_el_backend_activo_como_compresor_para_estrategias_llm():
    # "summary" necesita llm_call; con COTCOMPRESS_BACKEND=fake el "modelo" que
    # comprime es el mismo FakeBackend (su stream canned).
    body = {
        "strategy": "summary",
        "messages": [
            {
                "role": "user",
                "content": "primera pregunta",
            },
            {
                "role": "assistant",
                "content": "42",
                "thinking": "pensaba mucho en el problema paso a paso antes de responder",
            },
            {"role": "user", "content": "segunda pregunta"},
        ],
    }
    with client.stream("POST", "/api/chat", json=body) as response:
        lines = [json.loads(line) for line in response.iter_lines() if line]

    compression_events = [line for line in lines if line["type"] == "compression"]
    assert len(compression_events) == 1
    assert compression_events[0]["text"]
    assert compression_events[0]["ok"] is True


def test_chat_reinyecta_historial_con_roles_reales_y_reasoning_del_assistant(monkeypatch):
    captured = {}

    class CapturingBackend:
        async def stream_chat(self, messages, *, think=True):
            captured["messages"] = messages
            yield StreamChunk(type=ChunkType.THINKING, delta="razono")
            yield StreamChunk(type=ChunkType.CONTENT, delta="azul")

    monkeypatch.setattr(server_module, "get_backend", lambda: CapturingBackend())
    body = {
        "strategy": "custom",
        "messages": [
            {"role": "user", "content": "Pensá un color y no me lo digas"},
            {
                "role": "assistant",
                "content": "Ya pensé en uno",
                "thinking": "Elegí azul",
                "compressions": {
                    "custom": {
                        "text": ".- --.. ..- .-..",
                        "ok": True,
                    }
                },
            },
            {"role": "user", "content": "¿Cuál era?"},
        ],
    }

    with client.stream("POST", "/api/chat", json=body) as response:
        lines = [json.loads(line) for line in response.iter_lines() if line]

    assert lines[-1]["type"] == "done"
    messages = captured["messages"]
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert messages[1]["content"] == "Pensá un color y no me lo digas"
    assert messages[2]["content"].endswith("Ya pensé en uno")
    assert "reasoning_content" not in messages[2]
    assert ".- --.. ..- .-.." in messages[2]["content"]
    assert "assistant_internal_memory" in messages[2]["content"]
    assert "no imites JSON, Morse" in messages[0]["content"]
    assert messages[3]["content"] == "¿Cuál era?"


def test_chat_discard_preserva_historial_visible_sin_reasoning(monkeypatch):
    captured = {}

    class CapturingBackend:
        async def stream_chat(self, messages, *, think=True):
            captured["messages"] = messages
            yield StreamChunk(type=ChunkType.CONTENT, delta="sin memoria")

    monkeypatch.setattr(server_module, "get_backend", lambda: CapturingBackend())
    body = {
        "strategy": "discard",
        "messages": [
            {"role": "user", "content": "turno secreto"},
            {
                "role": "assistant",
                "content": "respuesta previa",
                "thinking": "razonamiento previo",
            },
            {"role": "user", "content": "turno actual"},
        ],
    }

    with client.stream("POST", "/api/chat", json=body) as response:
        list(response.iter_lines())

    assert captured["messages"][1:] == [
        {"role": "user", "content": "turno secreto"},
        {"role": "assistant", "content": "respuesta previa"},
        {"role": "user", "content": "turno actual"},
    ]
    assert captured["messages"][0]["role"] == "system"
    assert "PRIVATE_MEMORY_RECORDS" not in captured["messages"][0]["content"]


def test_chat_aplica_guard_final_a_memoria_filtrada_por_un_backend(monkeypatch):
    class LeakyBackend:
        async def stream_chat(self, messages, *, think=True):
            yield StreamChunk(type=ChunkType.CONTENT, delta="<assistant_internal_")
            yield StreamChunk(
                type=ChunkType.CONTENT,
                delta='memory compressed="true">secreto</assistant_internal_',
            )
            yield StreamChunk(type=ChunkType.CONTENT, delta="memory>Respuesta segura")

    monkeypatch.setattr(server_module, "get_backend", lambda: LeakyBackend())
    body = {
        "strategy": "full_cot",
        "messages": [{"role": "user", "content": "hola"}],
    }

    with client.stream("POST", "/api/chat", json=body) as response:
        lines = [json.loads(line) for line in response.iter_lines() if line]

    visible = "".join(
        line["delta"] for line in lines if line["type"] == ChunkType.CONTENT.value
    )
    assert visible == "Respuesta segura"
    assert lines[-1] == {
        "type": "done",
        "thinking": "",
        "content": "Respuesta segura",
    }
