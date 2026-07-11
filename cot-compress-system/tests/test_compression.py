"""Smoke tests del núcleo de compresión (no requieren modelo)."""

import json

from cotcompress.compression import get_strategy, CompressionSource
from cotcompress.compression.base import TurnReasoning
from cotcompress.compression.strategies import _coerce_json
from cotcompress.extraction import extract


def _turn():
    return TurnReasoning(cot="paso 1... paso 2...", answer="42")


def _rich_turn():
    return TurnReasoning(
        cot="Plan: sumar a y b.\nCalculo 3 + 4 = 7.\nDescarto restar.\nLuego 7 * 2 = 14.",
        answer="14",
    )


def test_full_cot_preserva_todo():
    r = get_strategy("full_cot").compress(_turn())
    assert r.text == "paso 1... paso 2..."


def test_answer_only_descarta_razonamiento():
    r = get_strategy("answer_only").compress(_turn())
    assert r.text == "42"


def test_discard_vacio():
    assert get_strategy("discard").compress(_turn()).text == ""


def test_extraction_think_tags():
    res = extract("<think>razono</think>respuesta")
    assert res.cot == "razono" and res.answer == "respuesta" and res.had_explicit_cot


def test_extraction_closing_think_tag_without_opening_tag():
    res = extract("razono</think>respuesta")
    assert res.cot == "razono" and res.answer == "respuesta" and res.had_explicit_cot


def test_extraction_sin_cot_expuesto():
    res = extract("solo respuesta")
    assert res.cot == "" and not res.had_explicit_cot


# --- Estrategias que necesitan compresión (rule / self / fallback) -----------


def test_structured_rule_produce_json_valido():
    r = get_strategy("structured").compress(_rich_turn(), source=CompressionSource.RULE)
    obj = json.loads(r.text)
    assert set(obj) == set(get_strategy("structured").FIELDS)
    assert any("7" in f or "14" in f for f in obj["hechos_derivados"])
    assert r.ok


def test_structured_self_con_llm_fake():
    payload = {
        "plan": ["sumar", "multiplicar"],
        "hechos_derivados": ["3+4=7"],
        "supuestos": [],
        "descartes": ["restar"],
        "conclusion": "7*2=14",
    }
    fake_llm = lambda prompt: "```json\n" + json.dumps(payload) + "\n```"  # noqa: E731
    r = get_strategy("structured").compress(
        _rich_turn(), source=CompressionSource.SELF, llm_call=fake_llm
    )
    assert r.ok and json.loads(r.text)["conclusion"] == "7*2=14"


def test_structured_prompt_exige_conservar_valores_concretos_y_ser_breve():
    captured = []
    payload = {
        "plan": [],
        "hechos_derivados": ["color elegido: azul"],
        "supuestos": [],
        "descartes": [],
        "conclusion": "mantener azul en secreto",
    }

    result = get_strategy("structured").compress(
        TurnReasoning(cot="Elegí azul y no debo revelarlo.", answer="Listo."),
        source=CompressionSource.SELF,
        llm_call=lambda prompt: captured.append(prompt) or json.dumps(payload),
    )

    assert json.loads(result.text)["hechos_derivados"] == ["color elegido: azul"]
    assert 'literalmente "azul"' in captured[0]
    assert "hasta 3 próximos pasos" in captured[0]
    assert "<reasoning>" in captured[0]


def test_structured_fallback_sin_llm():
    r = get_strategy("structured").compress(_rich_turn(), source=CompressionSource.SELF)
    assert not r.ok and r.fallback_reason and json.loads(r.text)  # JSON por reglas


def test_summary_rule_acorta():
    r = get_strategy("summary").compress(_rich_turn(), source=CompressionSource.RULE)
    assert 0 < len(r.text) < len(_rich_turn().cot)


def test_caveman_rule_es_telegrafico():
    r = get_strategy("caveman").compress(_rich_turn(), source=CompressionSource.RULE)
    assert r.text and "que" not in r.text.split()  # stopwords removidas


def test_caveman_llm_prompt_prohibe_meta_narracion_y_etiquetas_inventadas():
    captured = []

    def llm_call(prompt):
        captured.append(prompt)
        return "elegir azul\nno revelar"

    result = get_strategy("caveman").compress(
        TurnReasoning(cot="Elegiré azul y no debo revelarlo.", answer="Listo."),
        source=CompressionSource.SELF,
        llm_call=llm_call,
    )
    assert result.text == "elegir azul\nno revelar"
    assert 'no uses frases como "pensamiento interno"' in captured[0].lower()
    assert "no generes etiquetas" in captured[0].lower()
    assert "<reasoning>" in captured[0]


def test_llm_compressions_enforce_word_budgets():
    verbose = lambda _prompt: " ".join(f"w{i}" for i in range(300))  # noqa: E731
    summary = get_strategy("summary").compress(
        _rich_turn(), source=CompressionSource.SELF, llm_call=verbose
    )
    caveman = get_strategy("caveman").compress(
        _rich_turn(), source=CompressionSource.SELF, llm_call=verbose
    )
    assert len(summary.text.split()) <= len(_rich_turn().cot.split())
    assert len(caveman.text.split()) <= len(_rich_turn().cot.split())


def test_coerce_json_tolera_basura():
    assert _coerce_json("blah {\"a\": 1,} fin") == {"a": 1}
    assert _coerce_json("no hay json") is None
