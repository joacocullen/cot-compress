"""Tests de `run_custom_strategy` (M3): ejecución en subproceso, con timeout
y kill real, más el loopback HTTP de `llm_call` contra un servidor real."""

import json
import os
import threading
import time

import uvicorn

from cotcompress.compression.custom_strategy import (
    _code_calls_llm_call,
    _code_embeds_reasoning_in_llm_call,
    _effective_timeout,
    _make_loopback_llm_call,
    _morse_encode,
    build_reasoning_bound_prompt,
    morse_encode,
    run_custom_strategy,
    sample_words,
)


def test_custom_strategy_codigo_valido():
    code = "def compress(reasoning):\n    return reasoning[:5]\n"
    result = run_custom_strategy(code, "razonamiento largo de prueba", "42")
    assert result.ok
    assert result.text == "razon"


def test_custom_strategy_syntax_error():
    code = "def compress(reasoning)\n    return reasoning\n"  # falta ':'
    result = run_custom_strategy(code, "cot", "answer")
    assert not result.ok
    assert "SyntaxError" in result.fallback_reason
    assert result.text == "cot"  # preserva el original ante error


def test_custom_strategy_no_define_compress():
    code = "x = 1\n"
    result = run_custom_strategy(code, "cot", "answer")
    assert not result.ok
    assert "compress" in result.fallback_reason
    assert result.text == "cot"


def test_custom_strategy_retorno_no_str():
    code = "def compress(reasoning):\n    return 123\n"
    result = run_custom_strategy(code, "cot", "answer")
    assert not result.ok
    assert "TypeError" in result.fallback_reason
    assert result.text == "cot"


def test_custom_strategy_excepcion_en_runtime():
    code = "def compress(reasoning):\n    raise ValueError('boom')\n"
    result = run_custom_strategy(code, "cot", "answer")
    assert not result.ok
    assert "boom" in result.fallback_reason
    assert result.text == "cot"


def test_custom_strategy_import_no_permitido():
    code = "import os\n\ndef compress(reasoning):\n    return reasoning\n"
    result = run_custom_strategy(code, "cot", "answer")
    assert not result.ok
    assert "ImportError" in result.fallback_reason


def test_custom_strategy_import_permitido_funciona():
    code = "import re\n\ndef compress(reasoning):\n    return re.sub(r'\\s+', ' ', reasoning).strip()\n"
    result = run_custom_strategy(code, "  con   espacios  de más  ", "answer")
    assert result.ok
    assert result.text == "con espacios de más"


def test_custom_strategy_timeout_mata_el_proceso():
    code = "def compress(reasoning):\n    while True:\n        pass\n"
    start = time.monotonic()
    result = run_custom_strategy(code, "cot", "answer", timeout=2)
    elapsed = time.monotonic() - start
    assert not result.ok
    assert "timeout" in result.fallback_reason
    assert result.text == "cot"
    assert elapsed < 6  # no se cuelga esperando el join de más


def test_custom_strategy_da_mas_tiempo_si_llama_al_modelo():
    pure_code = "def compress(reasoning):\n    return reasoning\n"
    llm_code = "def compress(reasoning):\n    return llm_call('Pasalo a Morse')\n"

    assert _code_calls_llm_call(pure_code) is False
    assert _code_calls_llm_call(llm_code) is True
    assert _effective_timeout(pure_code, None) == 60
    assert _effective_timeout(llm_code, None) >= 180
    assert _effective_timeout(llm_code, 2) == 2


def test_custom_strategy_salida_grande_no_se_confunde_con_timeout():
    code = "def compress(reasoning):\n    return 'x' * 1_000_000\n"
    result = run_custom_strategy(code, "cot", "answer", timeout=5)

    assert result.ok, result.fallback_reason
    assert len(result.text) == 1_000_000


def test_reasoning_bound_prompt_agrega_cot_automaticamente_y_pide_solo_salida():
    reasoning = "El usuario pidió un color."
    prompt = build_reasoning_bound_prompt("Traducí a inglés", reasoning)

    assert "Traducí a inglés" in prompt
    assert reasoning in prompt
    assert "<transformed_reasoning>" in prompt
    assert "no como un asistente" in prompt
    assert "ni respondas la consulta" in prompt


def test_morse_se_resuelve_localmente_sin_llamar_al_modelo(monkeypatch):
    def should_not_open(*args, **kwargs):
        raise AssertionError("Morse no debería abrir el loopback LLM")

    monkeypatch.setattr(
        "cotcompress.compression.custom_strategy.urllib.request.urlopen",
        should_not_open,
    )
    llm_call = _make_loopback_llm_call(
        "http://127.0.0.1:8010", "Elegí azul."
    )

    assert llm_call("Traducí a código MorsE") == _morse_encode("Elegí azul.")
    assert llm_call("Traducí a código MorsE") == (
        ". .-.. . --. .. / .- --.. ..- .-.. .-.-.-"
    )


def test_helpers_locales_estan_disponibles_en_el_custom():
    code = (
        "def compress(reasoning):\n"
        "    return morse_encode(reasoning)\n"
    )

    result = run_custom_strategy(code, "Elegí azul.", "respuesta")

    assert result.ok, result.fallback_reason
    assert result.text == ". .-.. . --. .. / .- --.. ..- .-.. .-.-.-"


def test_sample_words_es_reproducible_y_preserva_el_orden():
    reasoning = "cero uno dos tres cuatro cinco seis siete ocho nueve"

    first = sample_words(reasoning, ratio=0.5, seed="demo")
    second = sample_words(reasoning, ratio=0.5, seed="demo")

    assert first == second
    assert len(first.split()) == 5
    positions = {word: index for index, word in enumerate(reasoning.split())}
    selected_positions = [positions[word] for word in first.split()]
    assert selected_positions == sorted(selected_positions)


def test_sample_words_sin_seed_deriva_una_del_reasoning():
    reasoning = "alpha beta gamma delta epsilon zeta eta theta"
    code = (
        "def compress(reasoning):\n"
        "    return sample_words(reasoning, ratio=0.5)\n"
    )

    first = run_custom_strategy(code, reasoning, "respuesta")
    second = run_custom_strategy(code, reasoning, "respuesta")

    assert first.ok, first.fallback_reason
    assert second.ok, second.fallback_reason
    assert first.text == second.text == sample_words(reasoning, ratio=0.5)
    assert len(first.text.split()) == 4


def test_sample_words_valida_ratio_y_conserva_al_menos_una_palabra():
    assert sample_words("única", ratio=0.5) == "única"
    assert sample_words("una dos", ratio=0) == ""

    code = "def compress(reasoning):\n    return sample_words(reasoning, ratio=1.5)\n"
    result = run_custom_strategy(code, "una dos tres", "respuesta")

    assert not result.ok
    assert "ratio debe estar entre 0 y 1" in result.fallback_reason
    assert result.text == "una dos tres"


def test_reasoning_bound_prompt_no_duplica_cot_con_codigo_viejo():
    reasoning = "razonamiento que ya estaba concatenado"
    prompt = build_reasoning_bound_prompt("resumime: " + reasoning, reasoning)

    assert prompt.count(reasoning) == 1
    assert f"<reasoning>\n{reasoning}\n</reasoning>" in prompt


def test_reasoning_bound_prompt_no_confunde_substring_con_cot_concatenado():
    reasoning = "No"
    prompt = build_reasoning_bound_prompt("No agregues preámbulo", reasoning)

    assert "INSTRUCCIÓN:\nNo agregues preámbulo" in prompt
    assert "<reasoning>\nNo\n</reasoning>" in prompt


def test_reasoning_bound_prompt_no_recorta_cot_corto_que_coincide_con_el_final():
    reasoning = "inglés"
    prompt = build_reasoning_bound_prompt("Traducí a inglés", reasoning)

    assert "INSTRUCCIÓN:\nTraducí a inglés" in prompt
    assert "<reasoning>\ninglés\n</reasoning>" in prompt


def test_reasoning_bound_prompt_deduplica_cot_corto_si_el_codigo_lo_embebio():
    reasoning = "corto"
    prompt = build_reasoning_bound_prompt(
        "Traducí: corto", reasoning, reasoning_embedded=True
    )

    assert prompt.count(reasoning) == 1
    assert "INSTRUCCIÓN:\nTraducí:" in prompt


def test_detecta_si_codigo_legacy_pasa_reasoning_a_llm_call():
    legacy = 'def compress(reasoning):\n    return llm_call("Traducí: " + reasoning)\n'
    current = 'def compress(reasoning):\n    return llm_call("Traducí a inglés")\n'

    assert _code_embeds_reasoning_in_llm_call(legacy) is True
    assert _code_embeds_reasoning_in_llm_call(current) is False


def test_reasoning_bound_prompt_no_duplica_si_el_prompt_es_el_cot():
    reasoning = "razonamiento pasado directamente"
    prompt = build_reasoning_bound_prompt(reasoning, reasoning)

    assert prompt.count(reasoning) == 1
    assert "Transformá el razonamiento manteniendo su significado." in prompt


def test_reasoning_bound_prompt_sin_reasoning_conserva_llamada_raw():
    assert build_reasoning_bound_prompt("prompt raw", None) == "prompt raw"


def test_loopback_llm_call_envia_reasoning_sin_respuesta(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b'{"text": "traducido"}'

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(
        "cotcompress.compression.custom_strategy.urllib.request.urlopen", fake_urlopen
    )
    llm_call = _make_loopback_llm_call("http://127.0.0.1:8010", "COT_SECRETO")

    assert llm_call("Traducí a inglés") == "traducido"
    assert captured["payload"] == {
        "prompt": "Traducí a inglés",
        "reasoning": "COT_SECRETO",
    }
    assert captured["timeout"] >= 180
    assert "RESPUESTA_SECRETA" not in json.dumps(captured["payload"])


def test_loopback_llm_call_marca_reasoning_legacy_embebido(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b'{"text": "traducido"}'

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data)
        return FakeResponse()

    monkeypatch.setattr(
        "cotcompress.compression.custom_strategy.urllib.request.urlopen", fake_urlopen
    )
    llm_call = _make_loopback_llm_call(
        "http://127.0.0.1:8010", "corto", reasoning_embedded=True
    )

    assert llm_call("Traducí: corto") == "traducido"
    assert captured["payload"]["reasoning_embedded"] is True


def _run_server_in_thread(app, port: int):
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    return server, thread


def test_custom_strategy_llm_call_hace_loopback_http():
    os.environ["COTCOMPRESS_BACKEND"] = "fake"
    port = 8099
    os.environ["COTCOMPRESS_SELF_URL"] = f"http://127.0.0.1:{port}"

    from cotcompress.api.server import app

    server, thread = _run_server_in_thread(app, port)
    try:
        code = (
            "def compress(reasoning):\n"
            "    return llm_call('resumime')\n"
        )
        result = run_custom_strategy(code, "un razonamiento cualquiera", "42")
        assert result.ok, result.fallback_reason
        assert result.text  # viene del contenido canned de FakeBackend
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        os.environ.pop("COTCOMPRESS_SELF_URL", None)
