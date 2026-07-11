"""StructFlowBench: instruction following multiturno con relaciones inter-turno.

Usamos su taxonomía de 6 relaciones estructurales entre turnos para operacionalizar
los TIPOS de dependencia (H3: el óptimo de c(·) cambia según el tipo de dependencia).
El grading es por JUEZ LLM (no hay respuesta numérica), vía un grader custom del
runner (RunConfig.grader). En el cluster, el juez es Gemma-4-31B servido en c4.

Schema: el dataset (Jinnan/StructFlowBench en el Hub) trae conversaciones con, por
turno, una instrucción y restricciones a verificar, y una relación con el turno
previo. El loader es defensivo ante variaciones de esquema; ver `_parse_example`.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .sharding import MultiTurnTask

# Las 6 relaciones inter-turno (taxonomía de StructFlowBench). Marcamos cuáles
# implican dependencia del RAZONAMIENTO/contexto previo (para H3).
RELATIONS = ("follow_up", "refinement", "recall", "expansion", "summarization", "format_control")
_DEPENDENT = {"refinement", "recall", "summarization"}   # dependen del contenido previo


@dataclass
class StructTurn:
    prompt: str
    relation: str = "follow_up"
    constraints: List[str] = field(default_factory=list)
    reference_answer: Optional[str] = None       # no se usa (juez LLM)
    depends_on_prev_reasoning: bool = False


def _parse_example(ex: dict, idx: int) -> MultiTurnTask:
    """Convierte un ejemplo del dataset en MultiTurnTask. Tolera varios esquemas."""
    conv = ex.get("conversations") or ex.get("turns") or ex.get("dialogue") or []
    turns: List[StructTurn] = []
    for t in conv:
        if isinstance(t, str):
            instr, rel, cons = t, "follow_up", []
        else:
            instr = t.get("instruction") or t.get("prompt") or t.get("content") or ""
            rel = (t.get("relation") or t.get("inter_turn_relation") or "follow_up").lower()
            cons = t.get("constraints") or t.get("checklist") or []
            if isinstance(cons, str):
                cons = [cons]
        rel = rel if rel in RELATIONS else "follow_up"
        turns.append(StructTurn(prompt=instr, relation=rel, constraints=list(cons),
                                depends_on_prev_reasoning=rel in _DEPENDENT))
    return MultiTurnTask(
        task_id=str(ex.get("id", f"structflow-{idx}")),
        turns=turns,
        meta={"grade_kind": "judge", "benchmark": "structflow",
              "dependency_types": [t.relation for t in turns]},
    )


def load_structflow(n: Optional[int] = None, *, path: Optional[str] = None, cache_dir: Optional[str] = None):
    """Carga StructFlowBench. Usa un JSON local (`path`), el Hub, o el fixture."""
    examples = None
    if path and os.path.exists(path):
        with open(path) as f:
            examples = json.load(f)
    else:
        try:
            from datasets import load_dataset

            ds = load_dataset("Jinnan/StructFlowBench", split="test", cache_dir=cache_dir)
            examples = list(ds)
        except Exception:
            examples = list(STRUCTFLOW_FIXTURE)
    tasks = [_parse_example(ex, i) for i, ex in enumerate(examples)]
    return tasks[:n] if n else tasks


# --- Juez LLM ----------------------------------------------------------------

_JUDGE_PROMPT = """\
Sos un evaluador estricto de seguimiento de instrucciones. Dada la INSTRUCCIÓN, la
RESPUESTA del modelo y una lista de RESTRICCIONES, decidí si la respuesta cumple
TODAS las restricciones. Respondé únicamente con PASS o FAIL.

INSTRUCCIÓN:
{instruction}

RESTRICCIONES:
{constraints}

RESPUESTA:
{answer}

VEREDICTO (PASS/FAIL):"""


def make_judge_grader(judge_call: Callable[[str], str]):
    """Grader para RunConfig.grader usando un juez LLM (`judge_call`: prompt->texto)."""

    def grader(answer: str, turn, task) -> bool:
        constraints = getattr(turn, "constraints", []) or ["La respuesta es apropiada y coherente."]
        prompt = _JUDGE_PROMPT.format(
            instruction=getattr(turn, "prompt", ""),
            constraints="\n".join(f"- {c}" for c in constraints),
            answer=answer,
        )
        verdict = (judge_call(prompt) or "").upper()
        # Tomamos el primer veredicto explícito.
        m = re.search(r"\b(PASS|FAIL)\b", verdict)
        return bool(m and m.group(1) == "PASS")

    return grader


STRUCTFLOW_FIXTURE = [
    {
        "id": "sf-fix-0",
        "conversations": [
            {"instruction": "Escribí un haiku sobre el otoño.",
             "relation": "follow_up", "constraints": ["Tiene 3 líneas", "Menciona el otoño"]},
            {"instruction": "Ahora reescribilo en una sola oración, manteniendo la imagen.",
             "relation": "refinement", "constraints": ["Una sola oración", "Conserva la imagen del haiku previo"]},
            {"instruction": "Resumí en 5 palabras qué pediste hasta ahora.",
             "relation": "summarization", "constraints": ["Exactamente 5 palabras"]},
        ],
    }
]
