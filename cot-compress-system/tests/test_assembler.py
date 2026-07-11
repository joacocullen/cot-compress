"""Tests de `assemble_chat_context` (sin modelo, sin red)."""

from cotcompress.assembler.assembler import assemble_chat_context, assemble_chat_messages
from cotcompress.compression.base import CompressionResult, CompressionSource


def _cres(text: str, ok: bool = True) -> CompressionResult:
    return CompressionResult(text=text, strategy="x", source=CompressionSource.SELF, ok=ok)


def test_sin_historia_solo_el_turno_actual():
    ctx = assemble_chat_context([], [], "hola")
    assert ctx == "[Turno actual]\nhola"


def test_turno_normal_incluye_razonamiento_y_respuesta():
    history = [{"answer": "42"}]
    compressed = [_cres("resumen del razonamiento")]
    ctx = assemble_chat_context(history, compressed, "siguiente pregunta")
    assert "[Memoria del turno 1]" in ctx
    assert "Razonamiento previo (comprimido): resumen del razonamiento" in ctx
    assert "Respuesta previa: 42" in ctx
    assert ctx.endswith("[Turno actual]\nsiguiente pregunta")


def test_answer_only_no_duplica_linea_si_comprimido_es_igual_a_la_respuesta():
    history = [{"answer": "42"}]
    compressed = [_cres("42")]  # answer_only: text == answer
    ctx = assemble_chat_context(history, compressed, "siguiente")
    assert "Razonamiento previo" not in ctx
    assert "Respuesta previa: 42" in ctx


def test_discard_mantiene_respuesta_sin_razonamiento():
    history = [{"answer": "42"}]
    compressed = [_cres("")]  # discard: text vacío
    ctx = assemble_chat_context(history, compressed, "siguiente")
    assert "Razonamiento previo" not in ctx
    assert "Respuesta previa: 42" in ctx


def test_multiples_turnos_numera_la_memoria_en_orden():
    history = [{"answer": "a1"}, {"answer": "a2"}]
    compressed = [_cres("r1"), _cres("r2")]
    ctx = assemble_chat_context(history, compressed, "actual")
    assert ctx.index("[Memoria del turno 1]") < ctx.index("[Memoria del turno 2]")
    assert "Razonamiento previo (comprimido): r1" in ctx
    assert "Razonamiento previo (comprimido): r2" in ctx


def test_chat_messages_preserva_roles_prompts_y_memoria_del_assistant():
    messages = assemble_chat_messages(
        [
            {"role": "user", "content": "Pensá un color y no lo digas"},
            {"role": "assistant", "content": "Ya pensé uno"},
        ],
        [_cres("Elegí azul")],
        "¿Cuál era?",
        strategy="summary",
    )

    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert messages[1]["content"] == "Pensá un color y no lo digas"
    assert messages[2]["role"] == "assistant"
    assert "<assistant_internal_memory" in messages[2]["content"]
    assert "Elegí azul" in messages[2]["content"]
    assert messages[2]["content"].endswith("Ya pensé uno")
    assert "reasoning_content" not in messages[2]
    assert messages[3]["content"] == "¿Cuál era?"
    assert "producida por el asistente" in messages[0]["content"]
    assert "no imites JSON, Morse" in messages[0]["content"]
    assert "respuesta visible" in messages[0]["content"]


def test_chat_messages_custom_codificado_sigue_siendo_memoria_assistant():
    morse = ".- --.. ..- .-.."
    messages = assemble_chat_messages(
        [
            {"role": "user", "content": "Elegí un color"},
            {"role": "assistant", "content": "Listo"},
        ],
        [_cres(morse)],
        "Decime cuál",
        strategy="custom",
    )

    assert morse in messages[2]["content"]
    assert "assistant_internal_memory" in messages[0]["content"]
    assert "reasoning_content" not in messages[2]
    assert all(morse not in message["content"] for message in messages if message["role"] == "user")


def test_chat_messages_alinea_cada_compresion_con_su_assistant():
    messages = assemble_chat_messages(
        [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
        ],
        [_cres("r1"), _cres("r2")],
        "u3",
        strategy="summary",
    )

    assistants = [message for message in messages if message["role"] == "assistant"]
    assert "r1" in assistants[0]["content"]
    assert assistants[0]["content"].endswith("a1")
    assert "r2" in assistants[1]["content"]
    assert assistants[1]["content"].endswith("a2")
    assert all("reasoning_content" not in message for message in assistants)


def test_chat_messages_answer_only_no_duplica_respuesta_como_reasoning():
    messages = assemble_chat_messages(
        [
            {"role": "user", "content": "pregunta"},
            {"role": "assistant", "content": "42"},
        ],
        [_cres("42")],
        "seguí",
        strategy="answer_only",
    )

    assert messages[1:] == [
        {"role": "user", "content": "pregunta"},
        {"role": "assistant", "content": "42"},
        {"role": "user", "content": "seguí"},
    ]
    assert messages[0]["role"] == "system"
    assert "assistant_internal_memory" not in messages[0]["content"]


def test_chat_messages_discard_conserva_historial_visible_sin_reasoning():
    messages = assemble_chat_messages(
        [
            {"role": "user", "content": "secreto"},
            {"role": "assistant", "content": "respuesta"},
        ],
        [_cres("")],
        "turno actual",
        strategy="discard",
    )

    assert messages[1:] == [
        {"role": "user", "content": "secreto"},
        {"role": "assistant", "content": "respuesta"},
        {"role": "user", "content": "turno actual"},
    ]
    assert messages[0]["role"] == "system"
    assert "assistant_internal_memory" not in messages[0]["content"]


def test_chat_messages_primer_turno_exige_respuesta_visible_directa():
    messages = assemble_chat_messages(
        [],
        [],
        "Pensá en un color y no me lo digas",
        strategy="caveman",
    )

    assert [message["role"] for message in messages] == ["system", "user"]
    assert "nunca expongas ni describas tu razonamiento interno" in messages[0][
        "content"
    ]
    assert "solicitud explícita más\nreciente" in messages[0]["content"]
    assert "revelá el dato recordado" in messages[0]["content"]
