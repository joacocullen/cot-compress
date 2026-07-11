"""Las cinco condiciones del eje de compresión + baselines.

Implementación de la función ``c(·)`` del paper. El eje, de menor a mayor pérdida
de información:

    full_cot -> structured -> summary -> caveman -> answer_only

Baseline extra (no en el eje): ``discard`` (sin reinyección de nada).

Cada estrategia soporta las tres FUENTES (``CompressionSource``), ortogonales:
    - SELF / EXTERNAL : usan ``llm_call`` (prompt -> texto). El que separa "texto
      reescrito" de "menos texto".
    - RULE            : compresión NO-LLM (truncado / reglas), ignora ``llm_call``.

Si una estrategia que necesita LLM se llama sin ``llm_call`` (p.ej. en tests o
cuando el proveedor ocultó el CoT), degrada al modo RULE con ``ok=False`` y
``fallback_reason`` registrado, en vez de romper.
"""

from __future__ import annotations

import json
import re
from typing import Callable, List, Optional

from .base import (
    CompressionResult,
    CompressionSource,
    CompressionStrategy,
    TurnReasoning,
    register,
)
from .prompts import (
    CAVEMAN_PROMPT,
    STRUCTURED_FIELDS,
    STRUCTURED_PROMPT,
    SUMMARY_PROMPT,
)


def _result(text: str, strat: str, source: CompressionSource, **kw) -> CompressionResult:
    return CompressionResult(text=text, strategy=strat, source=source, **kw)


# --- Helpers de texto (deterministas, para el modo RULE) ---------------------

_SENT_SPLIT = re.compile(r"(?<=[.!?;\n])\s+")
# Stopwords mínimas ES/EN para el modo caveman por reglas.
_STOP = frozenset(
    """a al algo and as at de del el en es la las lo los un una unos unas y o u
    que se su sus por para con sin the of to in is are was were be been being
    then thus so we i it this that these those there here como more then""".split()
)


def _lines(text: str) -> List[str]:
    """Parte en pasos no vacíos (por línea o por oración)."""
    raw = [s.strip() for s in re.split(r"[\n]+", text) if s.strip()]
    if len(raw) <= 1:
        raw = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    return raw


def _truncate_words(text: str, budget: int) -> str:
    words = text.split()
    if len(words) <= budget:
        return text.strip()
    return " ".join(words[:budget]).rstrip(",;:") + "…"


# --- Estrategias del eje -----------------------------------------------------


@register
class FullCoT(CompressionStrategy):
    """CoT total: se reinyecta el razonamiento completo. Cota superior de costo."""

    name = "full_cot"

    def compress(self, turn, *, source=CompressionSource.SELF, llm_call=None):
        return _result(turn.cot, self.name, source, ok=True)


@register
class StructuredState(CompressionStrategy):
    """Estado estructurado: JSON con campos fijos.

    Campos (también la unidad de la 'Descomposición' del paper):
    plan, hechos_derivados, supuestos, descartes, conclusion.
    Con source=RULE se extrae por reglas; con SELF/EXTERNAL lo genera un LLM y se
    valida/repara el JSON (fallback a reglas si no parsea).
    """

    name = "structured"
    FIELDS = STRUCTURED_FIELDS

    def compress(self, turn, *, source=CompressionSource.SELF, llm_call=None):
        if source is CompressionSource.RULE:
            return self._rule(turn, source)
        if llm_call is None:
            return self._fallback(turn, source, "sin llm_call")

        prompt = STRUCTURED_PROMPT.format(cot=turn.cot)
        raw = llm_call(prompt)
        obj = _coerce_json(raw)
        if obj is None:
            return self._fallback(turn, source, "JSON inválido del modelo")
        clean = {f: obj.get(f, [] if f != "conclusion" else "") for f in self.FIELDS}
        return _result(
            json.dumps(clean, ensure_ascii=False), self.name, source, ok=True
        )

    def _rule(self, turn, source) -> CompressionResult:
        steps = _lines(turn.cot)
        facts = [s for s in steps if re.search(r"\d|=", s)]
        plan = [s for s in steps if s not in facts][:4]
        obj = {
            "plan": plan,
            "hechos_derivados": facts[:8],
            "supuestos": [],
            "descartes": [],
            "conclusion": steps[-1] if steps else "",
        }
        return _result(json.dumps(obj, ensure_ascii=False), self.name, source, ok=True)

    def _fallback(self, turn, source, reason) -> CompressionResult:
        r = self._rule(turn, source)
        r.ok = False
        r.fallback_reason = reason
        return r


@register
class NaturalSummary(CompressionStrategy):
    """Resumen natural: prosa breve del razonamiento."""

    name = "summary"
    budget_words = 80

    def compress(self, turn, *, source=CompressionSource.SELF, llm_call=None):
        if source is CompressionSource.RULE:
            return self._rule(turn, source)
        if llm_call is None:
            return self._fallback(turn, source, "sin llm_call")
        prompt = SUMMARY_PROMPT.format(cot=turn.cot, budget=self.budget_words)
        text = (llm_call(prompt) or "").strip()
        if not text:
            return self._fallback(turn, source, "resumen vacío del modelo")
        budget = min(self.budget_words, max(1, len(turn.cot.split())))
        return _result(_truncate_words(text, budget), self.name, source, ok=True)

    def _rule(self, turn, source) -> CompressionResult:
        # Extractivo: primeras 2 + última oración (plan + conclusión), sin reescribir.
        steps = _lines(turn.cot)
        picked = steps[:2] + (steps[-1:] if len(steps) > 2 else [])
        text = _truncate_words(" ".join(picked), self.budget_words)
        return _result(text, self.name, source, ok=True)

    def _fallback(self, turn, source, reason) -> CompressionResult:
        r = self._rule(turn, source)
        r.ok = False
        r.fallback_reason = reason
        return r


@register
class Caveman(CompressionStrategy):
    """Caveman / chain-of-draft: razonamiento telegráfico, incluso agramatical."""

    name = "caveman"
    budget_words = 50

    def compress(self, turn, *, source=CompressionSource.SELF, llm_call=None):
        if source is CompressionSource.RULE:
            return self._rule(turn, source)
        if llm_call is None:
            return self._fallback(turn, source, "sin llm_call")
        text = (llm_call(CAVEMAN_PROMPT.format(cot=turn.cot)) or "").strip()
        if not text:
            return self._fallback(turn, source, "borrador vacío del modelo")
        budget = min(self.budget_words, max(1, len(turn.cot.split())))
        return _result(_truncate_words(text, budget), self.name, source, ok=True)

    def _rule(self, turn, source) -> CompressionResult:
        out: List[str] = []
        for line in _lines(turn.cot):
            toks = re.findall(r"[\w=+\-*/.]+", line.lower())
            kept = [t for t in toks if t not in _STOP]
            if kept:
                out.append(" ".join(kept))
        return _result("\n".join(out), self.name, source, ok=True)

    def _fallback(self, turn, source, reason) -> CompressionResult:
        r = self._rule(turn, source)
        r.ok = False
        r.fallback_reason = reason
        return r


@register
class AnswerOnly(CompressionStrategy):
    """Solo respuesta: se descarta el razonamiento, se conserva a_N. Cota inferior."""

    name = "answer_only"

    def compress(self, turn, *, source=CompressionSource.SELF, llm_call=None):
        return _result(turn.answer, self.name, source, ok=True)


@register
class Discard(CompressionStrategy):
    """Baseline de control: ni razonamiento ni respuesta se reinyectan."""

    name = "discard"

    def compress(self, turn, *, source=CompressionSource.SELF, llm_call=None):
        return _result("", self.name, source, ok=True)


# --- Reparación de JSON (modo SELF/EXTERNAL para `structured`) ----------------

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def _coerce_json(raw: Optional[str]) -> Optional[dict]:
    """Intenta extraer y parsear el primer objeto JSON de la salida del modelo.

    Tolera markdown (```json ... ```), texto alrededor y comas colgantes. Devuelve
    None si no se puede recuperar un objeto.
    """
    if not raw:
        return None
    m = _JSON_BLOCK.search(raw)
    if not m:
        return None
    blob = m.group(0)
    for candidate in (blob, re.sub(r",\s*([}\]])", r"\1", blob)):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None
